import XCTest
import MLX
@testable import HunyuanPaintMLX

final class TextureLookupTests: XCTestCase {
    // All points on the triangle have the same UV: where the camera hits is
    // irrelevant, but the test still exercises the renderer’s real UV lookup.
    func testCentersMidpointsAndClamping() throws {
        let renderer = MeshRender()
        renderer.loadMesh([-1,-1,0, 1,-1,0, 0,1,0], [0,1,2])
        let data = (0..<16).flatMap { Array(repeating: Float($0), count: 3) }
        let atlas = MLXArray(data, [4,4,3])
        let cases: [(Float, Float, Float)] = [
            (0.125, 0.125, 0), (0.625, 0.375, 6), (0.375, 0.625, 9),
            (0.50, 0.375, 5.5), (0, 1, 12), (1, 0, 3)
        ]
        for (u,v,expected) in cases {
            renderer.setUV([u,v, u,v, u,v], flipV: false)
            let lookup = renderer.texturedView(0, 0, 16, atlasSize: 4)
            let pixel = try XCTUnwrap(lookup.mask.asArray(Bool.self).firstIndex(of: true))
            let channels = lookup.sample(atlas).asArray(Float.self)
            for channel in 0..<3 {
                XCTAssertEqual(channels[3*pixel+channel], expected, accuracy: 1e-4)
            }
        }
    }
}

extension TextureLookupTests {
    func testVisibleFaceAndFootprintReconstructSamples() throws {
        let renderer = MeshRender()
        renderer.loadMesh([-1,-1,0, 1,-1,0, 1,1,0, -1,1,0], [0,1,2, 0,2,3])
        renderer.setUV([0,0, 1,0, 1,1, 0,1], flipV: false)
        XCTAssertNil(renderer.texturedView(0,0,16,atlasSize:4).surface)
        let lookup = renderer.texturedView(0,0,16,atlasSize:4,includeSurface:true)
        let geometry = try XCTUnwrap(lookup.surface)
        let face = geometry.faceIDs.asArray(Int32.self), bary = geometry.barycentrics.asArray(Float.self)
        XCTAssertEqual(Set(face), Set([0,1,2]))
        let mask = lookup.mask.asArray(Bool.self), footprint = geometry.footprint()
        let ids = footprint.indices.asArray(Int32.self), weights = footprint.weights.asArray(Float.self)
        let atlas = (0..<48).map { Float(($0*13)%31)/31 }
        let rgb = lookup.sample(MLXArray(atlas,[4,4,3])).asArray(Float.self)
        let uv: [[Float]] = [[0,0],[1,0],[1,1],[0,1]], triangles = [[0,1,2],[0,2,3]]
        for p in face.indices {
            XCTAssertEqual(mask[p], face[p] != 0)
            guard mask[p] else { continue }
            let vs = triangles[Int(face[p])-1]
            for axis in 0..<2 {
                let coord = (0..<3).reduce(Float(0)) { $0 + uv[vs[$1]][axis]*bary[3*p+$1] }
                let index = (0..<4).reduce(Float(0)) { sum,k in
                    let i = Int(ids[4*p+k])
                    return sum + weights[4*p+k]*Float(axis == 0 ? i%4 : i/4)
                }
                XCTAssertEqual(index, min(3,max(0,coord*4-0.5)), accuracy: 1e-5)
            }
            XCTAssertEqual(weights[(4*p)..<(4*p+4)].reduce(0,+),1,accuracy:1e-5)
            for c in 0..<3 {
                var value: Float = 0
                for k in 0..<4 { value += weights[4*p+k]*atlas[3*Int(ids[4*p+k])+c] }
                XCTAssertEqual(rgb[3*p+c],value,accuracy:1e-5)
            }
        }
    }
}

extension TextureLookupTests {
    func testReferenceVisibilityRejectsDenseOccluderAndMissingSurface() throws {
        // Front camera looks down source +Z: left panel stays at depth zero,
        // middle panel moves forward only in the dense mesh, right panel is absent.
        func panel(_ x: Float, _ z: Float) -> [Float] {
            [x-0.8,-1,z, x+0.8,-1,z, x,1,z]
        }
        let dense = MeshRender(orthoScale:2.4), target = MeshRender(orthoScale:2.4)
        dense.loadMesh(panel(-2,0)+panel(0,1), Array(UInt32(0)..<6))
        target.loadMesh(panel(-2,0)+panel(0,0)+panel(2,0), Array(UInt32(0)..<9), normalizedLike:dense)
        target.setUV([Float](repeating:0.5,count:18))
        let lookup = target.texturedView(0,0,96,atlasSize:4,includeSurface:true)
        let surface = try XCTUnwrap(lookup.surface)
        let ids = surface.faceIDs.asArray(Int32.self)
        let votes = target.referenceVisibility(surface,from:dense,elevation:0,azimuth:0).asArray(Bool.self)
        XCTAssertEqual(Set(ids),Set([0,1,2,3]))
        for i in ids.indices { XCTAssertEqual(votes[i],ids[i] == 1) }

        // Exercise the real validation entry point. The only disagreement is
        // over the two noncomparable panels: no residual correction is needed.
        let ref = MLXArray(ids.flatMap { Array(repeating: $0 > 1 ? Float(1) : 0, count:3) }, [96,96,3])
        var report = ""
        _ = try ReferenceValidation.run(atlas:zeros([96,96,3]), target:target, dense:dense,
                  colors:[ref], masks:[ones([96,96,1])], elevations:[0], angles:[0],
                  seen:ones([96,96]).asType(.bool), strength:1, isCancelled:{false}, report:{report=$0})
        XCTAssertTrue(report.contains("no correction needed"), report)
    }
}
