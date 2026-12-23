import XCTest
import AppKit
// ProjectStore + Models are compiled into this bundle (see project.yml) — same module.

/// Storage round-trip for PBR (Large) paint versions: the extra metallic-roughness
/// map is staged, committed, restored, and cleaned up alongside the albedo — and a
/// PBR commit that never produced an MR map is rejected rather than degraded.
@MainActor
final class ProjectStorePaintTests: XCTestCase {

    private var root: URL!
    private var store: ProjectStore!

    /// Tiny valid 1×1 PNG for the input image (applyImage re-encodes it to input.png).
    private static let tinyPNG = Data(base64Encoded:
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("psp-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        store = ProjectStore(rootDir: root)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    // MARK: - helpers

    private let sixViews: Set<String> = ["front", "left", "back", "right", "top", "bottom"]

    private func addViews(_ views: [String], from image: URL, for id: Project.ID) {
        for view in views { store.setMultiviewImage(fromURL: image, view: view, for: id) }
    }

    /// A committed shape generation the paint run can texture, plus the project id.
    private func makeShape() throws -> Project.ID {
        let p = store.newProject()
        let img = root.appendingPathComponent("in.png")
        try Self.tinyPNG.write(to: img)
        store.setImage(fromURL: img, for: p.id)
        store.setShapeModel(.multiview, for: p.id)
        addViews(["left", "back", "right", "top", "bottom"], from: img, for: p.id)
        XCTAssertNotNil(store.imageURL(for: store.project(p.id)!), "input image should process")

        let staged = try store.stageShapeRun(for: p.id)
        try Data(repeating: 7, count: 64).write(to: staged.mesh)   // stand-in mesh (>8 bytes)
        XCTAssertNil(store.commitShapeRun(staged))
        return p.id
    }

    /// Stage a paint run for `id` with the given model + seed.
    private func stagePaint(_ id: Project.ID, model: PaintModel, seed: UInt64?)
    throws -> ProjectStore.StagedPaintRun {
        store.setPaintModel(model, for: id)
        store.setPaintAdvanced(true, for: id)          // advanced surfaces the seed field
        store.setPaintSeed(seed, for: id)
        return try store.stagePaintRun(for: id)
    }

    private func writeMaps(_ staged: ProjectStore.StagedPaintRun, mr: Bool) throws {
        try Data(repeating: 1, count: 64).write(to: staged.outMesh)
        try Data(repeating: 2, count: 64).write(to: staged.outTexture)
        if mr { try Data(repeating: 3, count: 64).write(to: staged.outMR) }
    }

    func testPBRRepairDefaultsToOnButDoesNotAffectRGB() throws {
        let id = store.newProject().id
        store.setPaintModel(.large, for:id)
        XCTAssertTrue(try XCTUnwrap(store.project(id)).resolvedPaintSettings.repairOcclusions)
        store.setOcclusionRepair(false, for:id)
        let reopened = ProjectStore(rootDir:root)
        XCTAssertFalse(try XCTUnwrap(reopened.project(id)).resolvedPaintSettings.repairOcclusions)
        reopened.setOcclusionRepair(true, for:id)
        reopened.setPaintAdvanced(true, for:id)
        XCTAssertTrue(try XCTUnwrap(reopened.project(id)).resolvedPaintSettings.repairOcclusions)
        reopened.setPaintModel(.small, for:id)
        XCTAssertFalse(try XCTUnwrap(reopened.project(id)).resolvedPaintSettings.repairOcclusions)
    }

    func testImportedMeshPaintSnapshotsWithoutRegeneration() throws {
        let url = root.appendingPathComponent("triangle.obj")
        let obj = """
        v 0 0 0
        v 1 0 0
        v 0 1 0
        vt 0 0
        vt 1 0
        vt 0 1
        f 1/1 2/2 3/3
        """
        try obj.write(to: url, atomically: true, encoding: .utf8)
        let p = try store.importMesh(from: url, geometry: MeshImport.read(url))
        XCTAssertTrue(p.isImportedMesh)
        XCTAssertTrue(p.importedHasUV)
        XCTAssertEqual(p.generations.count, 1)
        XCTAssertThrowsError(try store.stagePaintRun(for: p.id)) // reference required
        let image = root.appendingPathComponent("import-reference.png")
        try Self.tinyPNG.write(to: image)
        store.setImage(fromURL: image, for: p.id)
        XCTAssertThrowsError(try store.stagePaintRun(for: p.id), "front alone must not start imported Paint")
        addViews(["left", "back", "top"], from: image, for: p.id)
        XCTAssertThrowsError(try store.stagePaintRun(for: p.id)) { error in
            guard case ProjectStore.StagingError.missingPaintViews(let views) = error else {
                return XCTFail("unexpected error: \(error)")
            }
            XCTAssertEqual(views, ["right"])  // a polar view cannot replace a cardinal
        }
        addViews(["right"], from: image, for: p.id)
        addViews(["bottom"], from: image, for: p.id)
        let first = try store.stagePaintRun(for: p.id)
        XCTAssertNotNil(first.preservedUV)
        XCTAssertNil(first.triangleLimit)
        XCTAssertEqual(Set(first.referenceViews.keys), sixViews)
        XCTAssertEqual(first.ownedReferenceViews.count, 5)
        XCTAssertTrue(first.source.isImported)
        XCTAssertEqual(first.source.triangleCountRaw, 1)
        let firstInput = first.image
        let firstTop = try XCTUnwrap(first.referenceViews["top"])
        store.clearMultiviewImage("top", for: p.id)
        XCTAssertTrue(FileManager.default.fileExists(atPath: firstTop.path))
        // A real binary tmesh fixture, preserving the original face count.
        let original = try Data(contentsOf: first.shapeMesh)
        var painted = original.prefix(8 + 3*24)
        painted.append(try Data(contentsOf: XCTUnwrap(first.preservedUV)))
        painted.append(original.suffix(12))
        try painted.write(to: first.outMesh)
        try Self.tinyPNG.write(to: first.outTexture)
        XCTAssertNil(store.commitPaintRun(first))
        let paint = try XCTUnwrap(store.project(p.id)?.currentGeneration)
        XCTAssertEqual(paint.inputFileName, firstInput.lastPathComponent)
        XCTAssertEqual(paint.paintPreservedUVRaw, true)
        XCTAssertTrue(FileManager.default.fileExists(atPath: firstInput.path))

        let reloaded = ProjectStore(rootDir: root)
        XCTAssertTrue(reloaded.project(p.id)!.isImportedMesh)
        XCTAssertTrue(reloaded.project(p.id)!.importedHasUV)
        // A bottom-only polar snapshot must stay bottom, never be relabelled top.
        reloaded.clearMultiviewImage("top", for: p.id)
        let five = try reloaded.stagePaintRun(for: p.id)
        XCTAssertEqual(Set(five.referenceViews.keys), sixViews.subtracting(["top"]))
        reloaded.discardPaintRun(five)
        reloaded.setMultiviewImage(fromURL: image, view: "top", for: p.id)
        let next = try reloaded.stagePaintRun(for: p.id)
        XCTAssertEqual(Set(next.referenceViews.keys), sixViews)
        XCTAssertNotEqual(next.referenceViews["top"], firstTop)
        XCTAssertNotEqual(next.image, firstInput)
        XCTAssertEqual(next.source.id, first.source.id)
        reloaded.discardPaintRun(next)
        XCTAssertFalse(FileManager.default.fileExists(atPath: next.image.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: firstInput.path))
        XCTAssertEqual(try String(contentsOf: url, encoding: .utf8), obj)
    }

    func testTriangleLimitAndAutomaticPaintSnapshot() throws {
        let p = store.newProject()
        let img = root.appendingPathComponent("auto.png")
        try Self.tinyPNG.write(to: img)
        store.setImage(fromURL: img, for: p.id)
        store.setShapeModel(.multiview, for: p.id)
        addViews(["left", "back", "right"], from: img, for: p.id)
        store.setTriangleLimit(100, for: p.id)
        store.setAutoPaint(true, for: p.id)
        store.setPaintModel(.small, for: p.id)
        let staged = try store.stageShapeRun(for: p.id)
        XCTAssertEqual(staged.settings.triangleLimit, 100)
        XCTAssertEqual(staged.autoPaintSettings?.model, .small)
        store.setAutoPaint(false, for: p.id)
        addViews(["top", "bottom"], from: img, for: p.id)   // auto must not acquire later guides
        store.setPaintModel(.large, for: p.id)
        store.setTriangleLimit(500, for: p.id)

        let positions: [SIMD3<Float>] = [SIMD3(0,0,0), SIMD3(1,0,0), SIMD3(0,1,0)]
        let faces: [SIMD3<UInt32>] = [SIMD3(0,1,2)]
        try MeshDecimator.serialize(positions: positions, faces: faces).write(to: staged.mesh)
        XCTAssertNil(store.commitShapeRun(staged, originalTriangleCount: 123))
        let gen = try XCTUnwrap(store.project(p.id)?.currentGeneration)
        XCTAssertEqual(gen.triangleLimitRaw, 100)
        XCTAssertEqual(gen.originalTriangleCountRaw, 123)
        XCTAssertEqual(gen.triangleCountRaw, 1)
        let paint = try store.stagePaintRun(for: p.id, sourceShapeID: staged.genID,
                                            settingsOverride: staged.autoPaintSettings)
        XCTAssertEqual(paint.settings.model, .small)
        XCTAssertEqual(paint.source.id, staged.genID)
        XCTAssertEqual(paint.image, staged.input)
        XCTAssertEqual(Set(paint.referenceViews.keys), sixViews.subtracting(["top", "bottom"]))
        XCTAssertTrue(paint.ownedReferenceViews.isEmpty)
        for (key, snapshot) in staged.extraViews { XCTAssertEqual(paint.referenceViews[key], snapshot) }
    }

    func testManualPaintCanCompleteSingleViewShapeWithoutChangingItsHistory() throws {
        let p = store.newProject()
        let img = root.appendingPathComponent("single.png")
        try Self.tinyPNG.write(to: img)
        store.setShapeModel(.small, for: p.id)
        store.setImage(fromURL: img, for: p.id)
        let shape = try store.stageShapeRun(for: p.id)
        XCTAssertTrue(shape.extraViews.isEmpty)
        try Data(repeating: 7, count: 64).write(to: shape.mesh)
        XCTAssertNil(store.commitShapeRun(shape))

        XCTAssertThrowsError(try store.stagePaintRun(for: p.id))
        addViews(["left", "back", "right", "top", "bottom"], from: img, for: p.id)
        let paint = try store.stagePaintRun(for: p.id)
        XCTAssertEqual(paint.referenceViews["front"], shape.input)
        XCTAssertEqual(Set(paint.referenceViews.keys), sixViews)
        XCTAssertEqual(paint.ownedReferenceViews.count, 5)
        let savedShape = try XCTUnwrap(store.project(p.id)?.currentGeneration)
        XCTAssertTrue(savedShape.multiViewImagesRaw?.isEmpty ?? true)
        store.discardPaintRun(paint)
    }

    func testShapeCommitRejectsMeshAboveLimit() throws {
        let p = store.newProject()
        let img = root.appendingPathComponent("limit.png")
        try Self.tinyPNG.write(to: img)
        store.setImage(fromURL: img, for: p.id)
        store.setTriangleLimit(100, for: p.id)
        let run = try store.stageShapeRun(for: p.id)
        let positions: [SIMD3<Float>] = [SIMD3(0,0,0), SIMD3(1,0,0), SIMD3(0,1,0)]
        let faces = Array(repeating: SIMD3<UInt32>(0,1,2), count: 101)
        try MeshDecimator.serialize(positions: positions, faces: faces).write(to: run.mesh)
        XCTAssertNotNil(store.commitShapeRun(run))
        XCTAssertTrue(store.project(p.id)!.generations.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: run.mesh.path))
    }

    // MARK: - commit

    func testPBRCommitRecordsMRAndSeed() throws {
        let id = try makeShape()
        let staged = try stagePaint(id, model: .large, seed: 4242)
        XCTAssertTrue(staged.isPBR)
        XCTAssertEqual(staged.seed, 4242)
        XCTAssertEqual(staged.outMR.lastPathComponent, "painted_\(staged.paintID.uuidString)_mr.png")

        try writeMaps(staged, mr: true)
        XCTAssertNil(store.commitPaintRun(staged))

        let gen = try XCTUnwrap(store.project(id)?.generations.last)
        XCTAssertTrue(gen.isPBR)
        XCTAssertEqual(gen.paintedMRFileName, staged.outMR.lastPathComponent)
        XCTAssertEqual(gen.paintedTextureFileName, staged.outTexture.lastPathComponent)
        XCTAssertEqual(gen.paintSeedRaw, 4242)
        XCTAssertEqual(gen.paintModel, .large)
        XCTAssertTrue(FileManager.default.fileExists(atPath: staged.outMR.path))

        // The viewer picks the PBR content variant when the MR map is present.
        if case .pbrMesh(_, _, let mr)? = store.currentViewerContent(for: store.project(id)!) {
            XCTAssertEqual(mr.lastPathComponent, staged.outMR.lastPathComponent)
        } else {
            XCTFail("expected .pbrMesh viewer content")
        }
    }

    func testColorCommitHasNoMRAndStagesButLeavesItUnwritten() throws {
        let id = try makeShape()
        let staged = try stagePaint(id, model: .small, seed: nil)
        XCTAssertFalse(staged.isPBR)
        try writeMaps(staged, mr: false)               // Color path never writes the MR map
        XCTAssertNil(store.commitPaintRun(staged))

        let gen = try XCTUnwrap(store.project(id)?.generations.last)
        XCTAssertFalse(gen.isPBR)
        XCTAssertNil(gen.paintedMRFileName)
        XCTAssertFalse(FileManager.default.fileExists(atPath: staged.outMR.path))
        if case .texturedMesh? = store.currentViewerContent(for: store.project(id)!) {} else {
            XCTFail("expected .texturedMesh viewer content for a Color version")
        }
    }

    /// A PBR run that finished without an MR map is rejected (not silently downgraded).
    func testPBRCommitWithoutMRFails() throws {
        let id = try makeShape()
        let staged = try stagePaint(id, model: .large, seed: 1)
        try writeMaps(staged, mr: false)               // outMR absent
        XCTAssertNotNil(store.commitPaintRun(staged))
        XCTAssertFalse(store.project(id)!.generations.contains { $0.isPainted })
        XCTAssertFalse(FileManager.default.fileExists(atPath: staged.outMesh.path))   // discarded
    }

    // MARK: - discard

    func testDiscardRemovesMR() throws {
        let id = try makeShape()
        let staged = try stagePaint(id, model: .large, seed: 9)
        try writeMaps(staged, mr: true)
        store.discardPaintRun(staged)
        for u in [staged.outMesh, staged.outTexture, staged.outMR] {
            XCTAssertFalse(FileManager.default.fileExists(atPath: u.path), "\(u.lastPathComponent) survived discard")
        }
    }

    // MARK: - delete cascade + orphan sweep

    func testDeletingShapeCascadesAndRemovesMR() throws {
        let id = try makeShape()
        let staged = try stagePaint(id, model: .large, seed: 5)
        try writeMaps(staged, mr: true)
        XCTAssertNil(store.commitPaintRun(staged))
        let shapeID = store.project(id)!.generations.first { $0.kind == .shape }!.id

        store.deleteGeneration(shapeID, for: id)       // cascades to the paint version
        XCTAssertTrue(store.project(id)!.generations.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: staged.outMR.path),
                       "the MR map should be swept with the cascaded paint version")
    }

    /// A reopened store sweeps a stray painted_*_mr.png no generation references.
    func testOrphanSweepRemovesStrayMR() throws {
        let id = try makeShape()
        let dir = root.appendingPathComponent("projects/\(id.uuidString)", isDirectory: true)
        let orphan = dir.appendingPathComponent("painted_\(UUID().uuidString)_mr.png")
        try Data(repeating: 4, count: 32).write(to: orphan)

        _ = ProjectStore(rootDir: root)               // load() runs sweepOrphanGenFiles()
        XCTAssertFalse(FileManager.default.fileExists(atPath: orphan.path))
    }
}
