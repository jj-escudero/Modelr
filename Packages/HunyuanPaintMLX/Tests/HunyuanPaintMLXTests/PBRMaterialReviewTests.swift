import XCTest
import MLX
@testable import HunyuanPaintMLX

final class PBRMaterialReviewTests: XCTestCase {
    let v: [Float] = [0,0,0, 1,0,0, 0,1,0], f: [UInt32] = [0,1,2]
    let uv: [Float] = [0,0, 1,0, 0,1], normals: [Float] = [0,0,1, 0,0,1, 0,0,1]
    let a = (0..<12).map { Float($0)/12 }, m = (0..<12).map { Float(12-$0)/12 }
    func apply(_ reviewer: PBRAlbedoReviewer?, _ stop: () -> Bool = { false }) throws -> [Float]? {
        try PBRMaterialReview.apply(reviewer,vertices:v,faces:f,uvs:uv,normals:normals,
                 size:2, albedo:MLXArray(a,[2,2,3]), mr:MLXArray(m,[2,2,3]),cancelled:stop)?.asArray(Float.self)
    }

    func testSnapshotAndIdentity() throws {
        XCTAssertEqual(try apply(nil),a)
        XCTAssertEqual(try apply({ _,_ in nil }),a)
        var expected = a; expected[2]=0.875
        let actual = try apply { snapshot, stop in
            XCTAssertFalse(stop())
            XCTAssertEqual(snapshot.vertices,self.v); XCTAssertEqual(snapshot.faces,self.f)
            XCTAssertEqual(snapshot.uvs,self.uv); XCTAssertEqual(snapshot.normals,self.normals)
            XCTAssertEqual(snapshot.metallicRoughness,self.m); XCTAssertEqual(snapshot.albedo,self.a)
            XCTAssertEqual(snapshot.size,2)
            var replacement=snapshot.albedo; replacement[2]=0.875
            return replacement
        }
        XCTAssertEqual(actual,expected)
    }

    func testRejectsMalformedOffersAndDiscardsCancelledResult() throws {
        for bad in [Float.nan,.infinity,-0.01,1.01] {
            XCTAssertThrowsError(try apply { state,_ in var edit=state.albedo;edit[3]=bad;return edit })
        }
        XCTAssertThrowsError(try apply { _,_ in [] })
        XCTAssertNil(try apply({ _,_ in XCTFail("called after cancel"); return nil }, {true}))
        var cancelled=false
        XCTAssertNil(try apply({ state,_ in cancelled=true;return state.albedo }, {cancelled}))
    }
}
