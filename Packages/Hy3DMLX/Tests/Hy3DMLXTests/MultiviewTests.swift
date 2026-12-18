import XCTest
@testable import Hy3DMLX

final class MultiviewTests: XCTestCase {
    func testCanonicalViewOrder() {
        XCTAssertEqual(ShapeGenerator.View.allCases.map(\.rawValue), [0, 1, 2, 3])
    }

    func testReferenceSinCosEmbedding() {
        let front = ShapeGenerator.viewEmbedding(.front, hidden: 4)
        XCTAssertEqual(front, [0, 0, 1, 1])
        let left = ShapeGenerator.viewEmbedding(.left, hidden: 4)
        XCTAssertEqual(left[0], sin(1), accuracy: 1e-6)
        XCTAssertEqual(left[1], sin(0.01), accuracy: 1e-6)
        XCTAssertEqual(left[2], cos(1), accuracy: 1e-6)
        XCTAssertEqual(left[3], cos(0.01), accuracy: 1e-6)
        let right = ShapeGenerator.viewEmbedding(.right, hidden: 4)
        XCTAssertEqual(right[0], sin(3), accuracy: 1e-6)
    }

    func testDetectsMultiviewConfigWithoutLoadingWeights() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let config = """
        depth: 16
        depth_single_blocks: 32
        num_latents: 3072
        scale_factor: 0.9990943042622529
        type: DinoImageEncoderMV # dino giant
        """
        try config.write(to: directory.appendingPathComponent("config.yaml"), atomically: true, encoding: .utf8)
        let parsed = try XCTUnwrap(ShapeGenerator.readConfig(directory.appendingPathComponent("weights.safetensors")))
        XCTAssertTrue(parsed.multiview)
        XCTAssertEqual(parsed.depth, 16)
        XCTAssertEqual(parsed.depthSingle, 32)
        XCTAssertEqual(parsed.numLatents, 3072)
        XCTAssertFalse(parsed.guidanceEmbed)
        XCTAssertEqual(parsed.scaleFactor, 0.9990943, accuracy: 1e-6)
    }
}
