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

    /// A committed shape generation the paint run can texture, plus the project id.
    private func makeShape() throws -> Project.ID {
        let p = store.newProject()
        let img = root.appendingPathComponent("in.png")
        try Self.tinyPNG.write(to: img)
        store.setImage(fromURL: img, for: p.id)
        XCTAssertNotNil(store.imageURL(for: store.project(p.id)!), "input image should process")

        store.setShapeModel(.multiview, for: p.id)
        for view in ["left","back","right"] { store.setMultiviewImage(fromURL: img, view: view, for: p.id) }
        let staged = try store.stageShapeRun(for: p.id)
        try MeshDecimator.serialize(positions: [SIMD3(0,0,0), SIMD3(1,0,0), SIMD3(0,1,0)], faces: [SIMD3(0,1,2)]).write(to: staged.mesh)
        XCTAssertNil(store.commitShapeRun(staged))
        return p.id
    }

    /// Stage a paint run for `id` with the given model + seed.
    private func stagePaint(_ id: Project.ID, model: PaintModel, seed: UInt64?)
    throws -> ProjectStore.StagedPaintRun {
        store.setPaintModel(model, for: id)
        store.setPaintSeed(seed, for: id)
        return try store.stagePaintRun(for: id)
    }

    private func writeMaps(_ staged: ProjectStore.StagedPaintRun, mr: Bool) throws {
        let shape = try Data(contentsOf: staged.shapeMesh)
        var painted = shape.dropLast(12)
        painted.append(Data(repeating: 0, count: 24))
        painted.append(shape.suffix(12))
        try painted.write(to: staged.outMesh)
        try Data(repeating: 2, count: 64).write(to: staged.outTexture)
        if mr { try Data(repeating: 3, count: 64).write(to: staged.outMR) }
    }

    func testBothPaintEnginesHaveFixedContractAndLegacyDefaultsToQuality() throws {
        let id = store.newProject().id
        XCTAssertEqual(PaintModel.allCases, [.trellis, .smd])
        XCTAssertEqual(PaintModel(legacyRaw: "small"), .trellis)
        XCTAssertEqual(PaintModel(legacyRaw: "large"), .trellis)
        store.setPaintModel(.smd, for: id)
        let reopened = ProjectStore(rootDir: root)
        let settings = try XCTUnwrap(reopened.project(id)).resolvedPaintSettings
        XCTAssertEqual(settings.model, .smd)
        XCTAssertEqual(settings.steps, 4)
        XCTAssertEqual(settings.res, 1024)
        XCTAssertEqual(settings.tex, 2048)
        XCTAssertEqual(PaintModel.trellis.steps, 12)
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
        XCTAssertThrowsError(try store.stagePaintRun(for: p.id))
        for view in ["left","back","right"] { store.setMultiviewImage(fromURL: image, view: view, for: p.id) }
        let first = try store.stagePaintRun(for: p.id)
        XCTAssertNotNil(first.preservedUV)
        XCTAssertNil(first.triangleLimit)
        XCTAssertEqual(Set(first.referenceViews.keys), ["front","left","back","right"])
        XCTAssertTrue(first.source.isImported)
        XCTAssertEqual(first.source.triangleCountRaw, 1)
        let firstInput = first.image
        store.setMultiviewImage(fromURL: image, view: "top", for: p.id)
        // A real binary tmesh fixture, preserving the original face count.
        let original = try Data(contentsOf: first.shapeMesh)
        var painted = original.prefix(8 + 3*24)
        painted.append(try Data(contentsOf: XCTUnwrap(first.preservedUV)))
        painted.append(original.suffix(12))
        try painted.write(to: first.outMesh)
        try Self.tinyPNG.write(to: first.outTexture)
        try Self.tinyPNG.write(to: first.outMR)
        XCTAssertNil(store.commitPaintRun(first))
        let paint = try XCTUnwrap(store.project(p.id)?.currentGeneration)
        XCTAssertEqual(paint.inputFileName, firstInput.lastPathComponent)
        XCTAssertEqual(paint.paintPreservedUVRaw, true)
        XCTAssertTrue(FileManager.default.fileExists(atPath: firstInput.path))

        let reloaded = ProjectStore(rootDir: root)
        XCTAssertTrue(reloaded.project(p.id)!.isImportedMesh)
        XCTAssertTrue(reloaded.project(p.id)!.importedHasUV)
        let next = try reloaded.stagePaintRun(for: p.id)
        XCTAssertEqual(Set(next.referenceViews.keys), ["front","left","back","right"])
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
        for view in ["left","back","right"] { store.setMultiviewImage(fromURL: img, view: view, for: p.id) }
        store.setTriangleLimit(100, for: p.id)
        store.setAutoPaint(true, for: p.id)
        store.setPaintModel(.trellis, for: p.id)
        let staged = try store.stageShapeRun(for: p.id)
        XCTAssertEqual(staged.settings.triangleLimit, 100)
        XCTAssertEqual(staged.autoPaintSettings?.model, .trellis)
        store.setAutoPaint(false, for: p.id)
        store.setPaintModel(.smd, for: p.id)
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
        XCTAssertEqual(paint.settings.model, .trellis)
        XCTAssertEqual(paint.source.id, staged.genID)
        XCTAssertEqual(paint.image, staged.input)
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
        let staged = try stagePaint(id, model: .smd, seed: 4242)
        XCTAssertEqual(staged.seed, 4242)
        XCTAssertEqual(staged.outMR.lastPathComponent, "painted_\(staged.paintID.uuidString)_mr.png")

        try writeMaps(staged, mr: true)
        XCTAssertNil(store.commitPaintRun(staged))

        let gen = try XCTUnwrap(store.project(id)?.generations.last)
        XCTAssertTrue(gen.isPBR)
        XCTAssertEqual(gen.paintedMRFileName, staged.outMR.lastPathComponent)
        XCTAssertEqual(gen.paintedTextureFileName, staged.outTexture.lastPathComponent)
        XCTAssertEqual(gen.paintSeedRaw, 4242)
        XCTAssertEqual(gen.paintModel, .smd)
        XCTAssertTrue(FileManager.default.fileExists(atPath: staged.outMR.path))

        // The viewer picks the PBR content variant when the MR map is present.
        if case .pbrMesh(_, _, let mr, _)? = store.currentViewerContent(for: store.project(id)!) {
            XCTAssertEqual(mr.lastPathComponent, staged.outMR.lastPathComponent)
        } else {
            XCTFail("expected .pbrMesh viewer content")
        }
    }

    func testLegacyColorGenerationStillDisplaysWithoutMR() throws {
        let id = try makeShape()
        let staged = try stagePaint(id, model: .trellis, seed: 1)
        try writeMaps(staged, mr: true)
        XCTAssertNil(store.commitPaintRun(staged))
        let path = root.appendingPathComponent("projects.json")
        var projects = try JSONSerialization.jsonObject(with: Data(contentsOf: path)) as! [[String: Any]]
        var generations = projects[0]["generationsRaw"] as! [[String: Any]]
        generations[generations.count-1]["paintModelRaw"] = "small"
        generations[generations.count-1]["paintedMRFileName"] = nil
        projects[0]["generationsRaw"] = generations
        projects[0]["paintModelRaw"] = "small"
        try JSONSerialization.data(withJSONObject: projects).write(to: path)
        let reopened = ProjectStore(rootDir: root)
        let project = try XCTUnwrap(reopened.project(id))
        XCTAssertEqual(project.paintModel, .trellis)
        XCTAssertEqual(project.currentGeneration?.paintModelLabel, "Color (legacy)")
        XCTAssertFalse(project.currentGeneration!.isPBR)
        if case .texturedMesh? = reopened.currentViewerContent(for: project) {} else {
            XCTFail("expected legacy textured mesh")
        }
    }

    /// A PBR run that finished without an MR map is rejected (not silently downgraded).
    func testPBRCommitWithoutMRFails() throws {
        let id = try makeShape()
        let staged = try stagePaint(id, model: .smd, seed: 1)
        try writeMaps(staged, mr: false)               // outMR absent
        XCTAssertNotNil(store.commitPaintRun(staged))
        XCTAssertFalse(store.project(id)!.generations.contains { $0.isPainted })
        XCTAssertFalse(FileManager.default.fileExists(atPath: staged.outMesh.path))   // discarded
    }

    // MARK: - discard

    func testDiscardRemovesMR() throws {
        let id = try makeShape()
        let staged = try stagePaint(id, model: .smd, seed: 9)
        try writeMaps(staged, mr: true)
        store.discardPaintRun(staged)
        for u in [staged.outMesh, staged.outTexture, staged.outMR] {
            XCTAssertFalse(FileManager.default.fileExists(atPath: u.path), "\(u.lastPathComponent) survived discard")
        }
    }

    // MARK: - delete cascade + orphan sweep

    func testDeletingShapeCascadesAndRemovesMR() throws {
        let id = try makeShape()
        let staged = try stagePaint(id, model: .smd, seed: 5)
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
