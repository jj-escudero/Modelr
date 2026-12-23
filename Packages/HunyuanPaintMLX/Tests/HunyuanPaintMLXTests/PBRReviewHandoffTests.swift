import XCTest
@testable import HunyuanPaintMLX

final class PBRReviewHandoffTests: XCTestCase {
    final class Model {}
    private enum Failure: Error { case cancelled }

    func testReviewedParentOutlivesGenerationNotModels() {
        var resident: Model? = Model()
        weak var weights = resident
        weak var conditioning: Model?
        var order=[String]()
        let parent = PBRReviewHandoff.prepare(forReviewer:true,generate:{ () -> Int? in
            let local=Model(); conditioning=local
            withExtendedLifetime((local,resident)) { XCTAssertNotNil(conditioning); XCTAssertNotNil(weights) }
            return 42
        },materialize:{ p in
            XCTAssertEqual(p,42);XCTAssertNil(conditioning);XCTAssertNotNil(weights);order.append("eval")
        },dropResidents:{resident=nil;order.append("drop")},releaseUnusedBuffers:{
            XCTAssertNil(weights);order.append("clear")
        })
        XCTAssertEqual(parent,42);XCTAssertEqual(order,["eval","drop","clear"])
    }

    func testOrdinaryAndIncompleteRunsKeepExistingCachePolicy() {
        func unexpected() { XCTFail("Unexpected change to resident/cache policy") }
        let plain=PBRReviewHandoff.prepare(forReviewer:false,generate:{7},materialize:{_ in unexpected()},
                                             dropResidents:unexpected,releaseUnusedBuffers:unexpected)
        XCTAssertEqual(plain,7)
        let none:Int?=PBRReviewHandoff.prepare(forReviewer:true,generate:{nil},materialize:{_ in unexpected()},
                                                dropResidents:unexpected,releaseUnusedBuffers:unexpected)
        XCTAssertNil(none)
        XCTAssertThrowsError(try PBRReviewHandoff.prepare(forReviewer:true,generate:{ () throws -> Int? in throw Failure.cancelled },
                      materialize:{_ in unexpected()},dropResidents:unexpected,releaseUnusedBuffers:unexpected))
    }
}
