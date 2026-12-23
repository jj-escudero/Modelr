import Foundation
import XCTest
import MLX
@testable import HunyuanPaintMLX

final class PalettePhotoTests: XCTestCase {
    // Lossless twins: 13x7 odd row width; palette entries are deliberately
    // far from their indices in every channel. No drawing or colour conversion
    // is used to manufacture the expected output.
    func testOpaqueIndexedPNGHasTheSameVisibleColoursAsTruecolour() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: dir) }
        let palette = dir.appendingPathComponent("indexed.png")
        let rgb = dir.appendingPathComponent("rgb.png")
        try XCTUnwrap(Data(base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHAgMAAACuHi+JAAAADFBMVEUVy9u1MCTyqjkxL8KV1iWIAAAAI0lEQVR4nGNgXc/awBD1IeoAw3rW9QwMH6I+ODCJhoo6IMQA0/8MA6ynf1AAAAAASUVORK5CYII=")).write(to: palette)
        try XCTUnwrap(Data(base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAA0AAAAHCAIAAABcElBNAAAAQ0lEQVR4nGMUPX2bgYFhQaonAwODbZUoAwODfWsnAwPDkzmSyOKMWw1U8KuAiDN+WmWJXwVEnNFQ/xB+FRBxxgFyHwAK5T51msMqMQAAAABJRU5ErkJggg==")).write(to: rgb)
        let expected = ImageX.prepRGBFlat(rgb.path, 17)
        XCTAssertGreaterThan(expected.max() ?? 0, 0.9)
        XCTAssertTrue(ImageX.prepRGBFlat(palette.path, 17) == expected)
    }

    func testRegistrationCanIgnoreInvisibleRGBWithoutChangingCoverage() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: dir) }
        let paths = ["iVBORw0KGgoAAAANSUhEUgAAAA0AAAAJCAYAAADpeqZqAAAAQ0lEQVR4nGNgIAMwgoijycb/idVgPfcsIxMyx3ruWbAhhABcEymABV3g7z3bMBibWenwKmyaKLMJERiHCWoiyyayAAB9mQ5749rU/gAAAABJRU5ErkJggg==","iVBORw0KGgoAAAANSUhEUgAAAA0AAAAJCAYAAADpeqZqAAAASElEQVR4nGP8//8/A6mABUQcSzEhWqfVnDOMTMgcqzlnGInRCNdEsvMYkMDfe7ZhMDaz0uFV2DRRZhMsMJiVCGsiyyZGcuIJAExsE9mNza7uAAAAAElFTkSuQmCC"]
        try Device.withDefaultDevice(.cpu) {
            var colours = [[Float]](), coverages = [[Float]]()
            for (i,png) in paths.enumerated() {
                let file = dir.appendingPathComponent("\(i).png")
                try XCTUnwrap(Data(base64Encoded: png)).write(to: file)
                let bounds: (minX: Float, maxX: Float, minY: Float, maxY: Float) = (2.3, 17.7, 3.1, 16.8)
                let q = try XCTUnwrap(ImageX.alignedReference(file.path, size: 20, bounds: bounds,
                                       silhouette: nil, associatedAlpha: true))
                colours.append((q.rgb * q.mask).asArray(Float.self))
                coverages.append(q.mask.asArray(Float.self))
            }
            XCTAssertTrue(coverages[0].contains { $0 > 0.1 && $0 < 0.9 })
            XCTAssertTrue(coverages[0] == coverages[1])
            XCTAssertTrue(colours[0] == colours[1])
        }
    }
}
