import XCTest
@testable import HunyuanPaintMLX

final class UniPCTrailingScheduleTests: XCTestCase {
    func testEveryPaintSettingUsesExactlyTheRequestedSteps() {
        for n in 4...30 {
            let (sig, ts)=uniPCSchedule(n)
            XCTAssertEqual(ts.count,n)
            XCTAssertEqual(sig.count,n+1)
            XCTAssertEqual(ts.first,999)
            XCTAssertEqual(sig.last,0)
            XCTAssertTrue(zip(ts,ts.dropFirst()).allSatisfy(>))
            XCTAssertTrue(zip(sig,sig.dropFirst()).allSatisfy(>))
        }
    }
    func testTrailingReferenceAtTiesAndEndpoints() {
        XCTAssertEqual(uniPCSchedule(16).timesteps,
                       [999,937,874,811,749,687,624,561,499,437,374,311,249,187,124,61])
        XCTAssertEqual(uniPCSchedule(19).timesteps.last,52)
        XCTAssertEqual(uniPCSchedule(10).timesteps,[999,899,799,699,599,499,399,299,199,99])
    }
}
