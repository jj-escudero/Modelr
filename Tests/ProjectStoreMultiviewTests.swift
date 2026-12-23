import XCTest
import AppKit

@MainActor
final class ProjectStoreMultiviewTests: XCTestCase {
    func testAutomaticPaintUsesOnlySnapshotAndManualCanAddPolarViews() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("polar-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = ProjectStore(rootDir: root)
        let p = store.newProject()
        func fixture(_ color: NSColor) -> NSImage {
            let image = NSImage(size: NSSize(width: 8, height: 8))
            image.lockFocus(); color.setFill(); NSRect(x: 1, y: 1, width: 6, height: 6).fill(); image.unlockFocus()
            return image
        }
        let red = fixture(.red), blue = fixture(.blue)
        store.setShapeModel(.multiview, for: p.id)
        store.setImage(red, for: p.id)
        for key in ["left","back","right","top"] { store.setMultiviewImage(red, view: key, for: p.id) }
        let run = try store.stageShapeRun(for: p.id)
        XCTAssertNotNil(run.extraViews["top"])
        XCTAssertNil(run.extraViews["bottom"])
        try Data(repeating: 7, count: 64).write(to: run.mesh)
        XCTAssertNil(store.commitShapeRun(run))

        let five = try store.stagePaintRun(for: p.id)
        XCTAssertEqual(Set(five.referenceViews.keys), ["front","left","back","right","top"])
        store.discardPaintRun(five)
        // Add or swap polar views after generation without altering the saved Shape.
        store.setMultiviewImage(blue, view: "top", for: p.id)
        store.setMultiviewImage(blue, view: "bottom", for: p.id)
        let automatic = try store.stagePaintRun(for: p.id, sourceShapeID: run.genID)
        XCTAssertNil(automatic.referenceViews["bottom"])
        XCTAssertEqual(automatic.referenceViews["top"], run.extraViews["top"])
        store.discardPaintRun(automatic)
        let manual = try store.stagePaintRun(for: p.id)
        XCTAssertEqual(manual.referenceViews.count, 6)
        XCTAssertEqual(manual.ownedReferenceViews.count, 2)
        XCTAssertNotEqual(manual.referenceViews["top"], run.extraViews["top"])
        let manualTop = try XCTUnwrap(manual.referenceViews["top"])
        let manualBottom = try XCTUnwrap(manual.referenceViews["bottom"])
        store.clearMultiviewImage("top", for: p.id)
        store.clearMultiviewImage("bottom", for: p.id)
        XCTAssertTrue(FileManager.default.fileExists(atPath: manualTop.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: manualBottom.path))

        try Data(repeating: 1, count: 64).write(to: manual.outMesh)
        try Data(repeating: 1, count: 64).write(to: manual.outTexture)
        XCTAssertNil(store.commitPaintRun(manual))
        let paint = try XCTUnwrap(store.project(p.id)?.currentGeneration)
        XCTAssertEqual(paint.multiViewImagesRaw?["top"], manualTop.lastPathComponent)
        XCTAssertEqual(paint.multiViewImagesRaw?["bottom"], manualBottom.lastPathComponent)
        store.restoreGeneration(paint.id, for: p.id)
        XCTAssertNotNil(store.multiviewURL("bottom", for: store.project(p.id)!))
        store.restoreGeneration(run.genID, for: p.id)
        XCTAssertNil(store.multiviewURL("bottom", for: store.project(p.id)!))
        XCTAssertNotNil(store.multiviewURL("top", for: store.project(p.id)!))
        store.deleteGeneration(paint.id, for: p.id)
        XCTAssertFalse(FileManager.default.fileExists(atPath: manualTop.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: manualBottom.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: run.extraViews["top"]!.path))
    }

    func testDenseSourceAndSixPaintReferencesSurviveReload() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("dense-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = ProjectStore(rootDir: root)
        let p = store.newProject()
        let image = NSImage(size: NSSize(width: 8, height: 8))
        image.lockFocus(); NSColor.red.setFill(); NSRect(x: 1, y: 1, width: 6, height: 6).fill(); image.unlockFocus()
        store.setShapeModel(.multiview, for: p.id)
        store.setImage(image, for: p.id)
        store.setTriangleLimit(100, for: p.id)
        for key in ["left","back","right"] { store.setMultiviewImage(image, view: key, for: p.id) }
        let staged = try store.stageShapeRun(for: p.id)
        let positions: [SIMD3<Float>] = [SIMD3(0,0,0), SIMD3(1,0,0), SIMD3(0,1,0)]
        let face = SIMD3<UInt32>(0,1,2)
        try MeshDecimator.serialize(positions: positions, faces: [face]).write(to: staged.mesh)
        try MeshDecimator.serialize(positions: positions, faces: Array(repeating: face, count: 101)).write(to: staged.denseMesh)
        XCTAssertNil(store.commitShapeRun(staged, originalTriangleCount: 101))
        let reload = ProjectStore(rootDir: root)
        let four = try reload.stagePaintRun(for: p.id)
        XCTAssertEqual(Set(four.referenceViews.keys), ["front","left","back","right"])
        reload.discardPaintRun(four)
        for key in ["top", "bottom"] { reload.setMultiviewImage(image, view: key, for: p.id) }
        let paint = try reload.stagePaintRun(for: p.id)
        XCTAssertEqual(paint.denseMesh, staged.denseMesh)
        XCTAssertEqual(paint.referenceViews["front"], staged.input)
        for key in ["left","back","right"] { XCTAssertEqual(paint.referenceViews[key], staged.extraViews[key]) }
        reload.setPaintDenseBake(false, for: p.id)
        reload.setPaintProjection(false, for: p.id)
        let required = Set(["front", "left", "back", "right", "top", "bottom"])
        XCTAssertEqual(Set(paint.referenceViews.keys), required)
        reload.discardPaintRun(paint)

        reload.setPaintModel(.large, for: p.id)
        reload.setDiffusionReferences(false, for: p.id) // legacy preference cannot disable conditioning on supplied PBR references
        let guided = try reload.stagePaintRun(for: p.id)
        XCTAssertTrue(guided.settings.diffusionReferences)
        XCTAssertFalse(guided.settings.projectReferences)
        XCTAssertNil(guided.denseMesh)
        XCTAssertEqual(Set(guided.referenceViews.keys), required)
        reload.discardPaintRun(guided)

        reload.setPaintModel(.small, for: p.id)
        let color = try reload.stagePaintRun(for: p.id)
        XCTAssertFalse(color.settings.diffusionReferences)
        XCTAssertTrue(color.settings.projectReferences)
        XCTAssertEqual(Set(color.referenceViews.keys), required)
        reload.discardPaintRun(color)
        reload.deleteGeneration(staged.genID, for: p.id)
        XCTAssertFalse(FileManager.default.fileExists(atPath: staged.denseMesh.path))
    }

    func testMultiviewStagesSnapshotsAndPersistsHistory() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("mv-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = ProjectStore(rootDir: root)
        let p = store.newProject()
        let image = NSImage(size: NSSize(width: 8, height: 8))
        image.lockFocus(); NSColor.red.setFill(); NSRect(x: 0, y: 0, width: 8, height: 8).fill(); image.unlockFocus()
        store.setImage(image, for: p.id)
        store.setShapeModel(.multiview, for: p.id)
        XCTAssertThrowsError(try store.stageShapeRun(for: p.id))
        for view in ["left", "back", "right"] { store.setMultiviewImage(image, view: view, for: p.id) }
        let staged = try store.stageShapeRun(for: p.id)
        XCTAssertEqual(Set(staged.extraViews.keys), Set(["left", "back", "right"]))
        XCTAssertTrue(staged.extraViews.values.allSatisfy { FileManager.default.fileExists(atPath: $0.path) })
        try Data(repeating: 7, count: 64).write(to: staged.mesh)
        XCTAssertNil(store.commitShapeRun(staged))
        let reloaded = ProjectStore(rootDir: root)
        let project = try XCTUnwrap(reloaded.project(p.id))
        XCTAssertEqual(project.shapeModel, .multiview)
        let generation = try XCTUnwrap(project.generations.last)
        XCTAssertEqual(Set(generation.multiViewImagesRaw?.keys.map { $0 } ?? []), Set(["left", "back", "right"]))
        reloaded.restoreGeneration(generation.id, for: p.id)
        let restored = try XCTUnwrap(reloaded.project(p.id))
        for view in ["left", "back", "right"] { XCTAssertNotNil(reloaded.multiviewURL(view, for: restored)) }
        reloaded.deleteGeneration(generation.id, for: p.id)
        XCTAssertTrue(staged.extraViews.values.allSatisfy { !FileManager.default.fileExists(atPath: $0.path) })
    }
}
