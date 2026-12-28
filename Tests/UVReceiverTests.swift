import XCTest

final class UVReceiverTests: XCTestCase {
    func testFreshAtlasPreservesOrderedCornersAndNormals() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let source = dir.appendingPathComponent("source.mesh"), result = dir.appendingPathComponent("out.tmesh")
        let vertices: [SIMD3<Float>] = [SIMD3(-1,-1,-1),SIMD3(1,-1,-1),SIMD3(1,1,-1),SIMD3(-1,1,-1),SIMD3(-1,-1,1),SIMD3(1,-1,1),SIMD3(1,1,1),SIMD3(-1,1,1)]
        let faces: [SIMD3<UInt32>] = [SIMD3(0,2,1),SIMD3(0,3,2),SIMD3(4,5,6),SIMD3(4,6,7),SIMD3(0,1,5),SIMD3(0,5,4),SIMD3(3,7,6),SIMD3(3,6,2),SIMD3(0,4,7),SIMD3(0,7,3),SIMD3(1,2,6),SIMD3(1,6,5)]
        try MeshDecimator.serialize(positions: vertices, faces: faces).write(to: source)
        try UVReceiver.makeReceiver(source: source, to: result)
        let a = try MeshExporter.read(meshURL: source, textureURL: nil)
        let b = try MeshExporter.read(meshURL: result, textureURL: result)
        XCTAssertEqual(a.faceCount, b.faceCount)
        XCTAssertGreaterThan(b.vertCount, a.vertCount)
        XCTAssertTrue(b.uvs!.allSatisfy { $0.isFinite && (0...1).contains($0) })
        for (original, remapped) in zip(a.indices, b.indices) {
            let i = Int(original)*3, j = Int(remapped)*3
            XCTAssertEqual(Array(a.verts[i..<i+3]), Array(b.verts[j..<j+3]))
            XCTAssertEqual(Array(a.normals[i..<i+3]), Array(b.normals[j..<j+3]))
        }
    }

    func testTwoIndependentUnwrapsAreEquivalentAndPreserveSource() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let source = dir.appendingPathComponent("a.mesh")
        let first = dir.appendingPathComponent("first.tmesh"), second = dir.appendingPathComponent("second.tmesh")
        try MeshDecimator.serialize(positions: [SIMD3(0,0,0), SIMD3(1,0,0), SIMD3(0,1,0)], faces: [SIMD3(0,1,2)]).write(to: source)
        let immutable = try Data(contentsOf: source)
        try UVReceiver.makeReceiver(source: source, to: first)
        try UVReceiver.makeReceiver(source: source, to: second)
        XCTAssertEqual(try Data(contentsOf: first), try Data(contentsOf: second))
        XCTAssertEqual(try Data(contentsOf: source), immutable)
    }

    func testRejectsPaintReceiverMasqueradingAsOriginalShape() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let source = dir.appendingPathComponent("a.mesh")
        let painted = dir.appendingPathComponent("paint.tmesh")
        try MeshDecimator.serialize(positions: [SIMD3(0,0,0), SIMD3(1,0,0), SIMD3(0,1,0)], faces: [SIMD3(0,1,2)]).write(to: source)
        try UVReceiver.makeReceiver(source: source, to: painted)
        XCTAssertThrowsError(try UVReceiver.makeReceiver(source: painted, to: dir.appendingPathComponent("bad.tmesh")))
    }
}
