import XCTest
@testable import HunyuanPaintMLX

final class PBRResidualNormTests: XCTestCase {
    func testCheckpointEpsilonReachesBothPBRPassesOnlyWhenRequested() {
        let w = W([:])
        var wrap = PBRWrapper(main: w, dual: w)
        for enabled in [false, true] {
            wrap.checkpointResidualNorm = enabled
            for reference in [false, true] {
                let net = wrap.backbone(reference: reference)
                XCTAssertEqual(net.residualEpsilon, enabled ? 1e-5 : 1e-6)
                XCTAssertTrue(net.pbr)
                XCTAssertEqual(net.useMa, !reference)
                XCTAssertEqual(net.useRa, !reference)
                XCTAssertEqual(net.useDino, !reference)
            }
        }
        XCTAssertEqual(PaintUNet(w).residualEpsilon, 1e-6)
    }
}
