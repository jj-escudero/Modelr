import XCTest
import AppKit

@MainActor
final class ProjectStoreMultiviewTests: XCTestCase {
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
