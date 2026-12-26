import XCTest
import simd

final class ShapeMeshOptimizerTests: XCTestCase {
    func testPipelineCapsThenTargetsTenPercentAndIsDeterministic() throws {
        let (p, f) = MeshDecimatorTests.icosphere(subdivisions: 3)
        let a = try ShapeMeshOptimizer.prepare(positions: p, faces: f, maximum: 900)
        let b = try ShapeMeshOptimizer.prepare(positions: p, faces: f, maximum: 900)
        XCTAssertFalse(a.usedFallback)
        XCTAssertEqual(a.intermediateFaces, 900)
        XCTAssertEqual(a.stats?.target_faces, 810)
        // The spherical fixture is deliberately tight to its dense surface:
        // the safety guard may stop short rather than deform it.
        XCTAssertGreaterThanOrEqual(a.faces.count, 810)
        XCTAssertLessThan(a.faces.count, 900)
        XCTAssertEqual(a.positions, b.positions)
        XCTAssertEqual(a.faces, b.faces)
        XCTAssertTrue(MeshDecimatorTests.isClosedManifold(a.faces))
        for t in a.faces {
            let x = a.positions[Int(t.x)], y = a.positions[Int(t.y)], z = a.positions[Int(t.z)]
            let n = simd_cross(y-x, z-x)
            XCTAssertGreaterThan(simd_dot(n, x+y+z), 0, "outward winding")
        }
        XCTAssertLessThan(a.positions.map { abs(simd_length($0)-1) }.max()!, 0.045)
    }

    func testWithoutConfiguredCapStillOptimizesNewMesh() throws {
        let (p, f) = MeshDecimatorTests.torus(rings: 32, sides: 16)
        let a = try ShapeMeshOptimizer.prepare(positions: p, faces: f, maximum: nil)
        XCTAssertFalse(a.usedFallback)
        XCTAssertEqual(a.intermediateFaces, f.count)
        XCTAssertEqual(a.faces.count, 922)
        XCTAssertTrue(MeshDecimatorTests.isClosedManifold(a.faces))
    }

    func testOpenBoundaryAndDetachedDegenerateFacesArePreserved() throws {
        var p: [SIMD3<Float>] = []
        let n = 13
        for y in 0..<n {
            for x in 0..<n { p.append(SIMD3(Float(x)/12, Float(y)/12, 0)) }
        }
        var f: [SIMD3<UInt32>] = []
        for y in 0..<n-1 {
            for x in 0..<n-1 {
                let a = UInt32(y*n+x), b = a+1, c = a+UInt32(n), d = c+1
                f.append(SIMD3(a,b,d)); f.append(SIMD3(a,d,c))
            }
        }
        let offset = UInt32(p.count)
        p.append(contentsOf: [SIMD3(3,0,0), SIMD3(3,1,0), SIMD3(3,2,0)])
        f.append(SIMD3(offset,offset,offset+1))
        f.append(SIMD3(offset,offset+1,offset+2))
        let a = try ShapeMeshOptimizer.optimize(positions: p, faces: f, densePositions: p, denseFaces: f)
        XCTAssertFalse(a.usedFallback)
        XCTAssertLessThan(a.faces.count, f.count)
        XCTAssertEqual(boundary(p,f), boundary(a.positions,a.faces))
        // Preserve the actual disconnected degenerate corners, not merely their count.
        XCTAssertEqual(Array(a.faces.suffix(2)).map { corners(a.positions,$0) },
                       Array(f.suffix(2)).map { corners(p,$0) })
        XCTAssertTrue(a.positions.allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite })
    }

    func testTinyComponentsAndImpossibleTargetKeepSafeInput() throws {
        let (p, f) = MeshDecimatorTests.icosphere(subdivisions: 0)
        let a = try ShapeMeshOptimizer.optimize(positions:p,faces:f,densePositions:p,denseFaces:f)
        XCTAssertEqual(a.positions,p)
        XCTAssertEqual(a.faces,f)
        XCTAssertEqual(a.stats?.collapses, 0)
        XCTAssertEqual(a.stats?.flips, 0)
    }

    func testInvalidIndexAndNaNFailBeforeNativeWork() throws {
        let p: [SIMD3<Float>] = [SIMD3(0,0,0),SIMD3(1,0,0),SIMD3(0,1,0)]
        XCTAssertThrowsError(try ShapeMeshOptimizer.prepare(positions:p,faces:[SIMD3(0,1,44)],maximum:100))
        var bad = p; bad[1].x = .nan
        XCTAssertThrowsError(try ShapeMeshOptimizer.prepare(positions:bad,faces:[SIMD3(0,1,2)],maximum:nil))
    }

    func testCooperativeCancellationDuringNativeWork() throws {
        let (p, f) = MeshDecimatorTests.icosphere(subdivisions: 4)
        var calls = 0
        XCTAssertThrowsError(try ShapeMeshOptimizer.optimize(positions:p,faces:f,densePositions:p,denseFaces:f,
            isCancelled: { calls += 1; return calls > 7 })) { error in
            XCTAssertTrue(error is CancellationError)
        }
        XCTAssertGreaterThan(calls, 7)
    }

    func testOptimizedMeshReceiverAndGLBExport() throws {
        let (p, f) = MeshDecimatorTests.torus(rings: 32, sides: 16)
        let out = try ShapeMeshOptimizer.prepare(positions:p,faces:f,maximum:nil)
        XCTAssertEqual(out.faces.count, 922)
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:true)
        defer { try? FileManager.default.removeItem(at:dir) }
        try verifyReceiverAndExport(out, in: dir)
    }

    /// The five STEP 6 private benchmark files are external, not bundled in the
    /// repository or app. Supply their root explicitly to run exact A/B guards.
    func testApprovedStep6Fixtures() throws {
        let env = ProcessInfo.processInfo.environment
        guard let root = env["MODELR_STEP6_FIXTURE_ROOT"] else {
            throw XCTSkip("Set MODELR_STEP6_FIXTURE_ROOT to the archived four-view STEP 6 directory")
        }
        let reference = URL(fileURLWithPath:root)
        let supplied = env["MODELR_STEP6_REGRESSION_OUT"].map { URL(fileURLWithPath:$0) }
        let output = supplied ?? FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at:output,withIntermediateDirectories:true)
        defer { if supplied == nil { try? FileManager.default.removeItem(at:output) } }
        for (asset,budget) in [("moto",4000),("centauro",4000),("tortuga",3500),("traje",3500),("orco",3500)] {
            let dense = try XCTUnwrap(MeshDecimator.parse(Data(contentsOf:reference.appendingPathComponent("baseline/\(asset)/dense.mesh"))))
            let expected = try XCTUnwrap(MeshDecimator.parse(Data(contentsOf:reference.appendingPathComponent("outputs/\(asset)/flip-safe-90.mesh"))))
            let start = Date()
            let actual = try ShapeMeshOptimizer.prepare(positions:dense.positions,faces:dense.faces,maximum:budget)
            XCTAssertFalse(actual.usedFallback, asset)
            XCTAssertEqual(actual.faces, expected.faces, asset)
            XCTAssertEqual(actual.positions, expected.positions, asset)
            XCTAssertNotNil(actual.stats, asset)
            let dir = output.appendingPathComponent(asset)
            try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:true)
            try verifyReceiverAndExport(actual, in:dir)
            print("[STEP6 regression] \(asset) \(actual.intermediateFaces)→\(actual.faces.count) triangles; exact position/index match: \(actual.positions == expected.positions && actual.faces == expected.faces); native optimization \((actual.stats?.reduce_seconds ?? 0)+(actual.stats?.flip_seconds ?? 0))s; whole cap/opt/UV/export \(Date().timeIntervalSince(start))s")
        }
    }

    private func verifyReceiverAndExport(_ out: ShapeMeshOptimizer.Result, in dir: URL) throws {
        let source = dir.appendingPathComponent("shape.mesh"), receiver = dir.appendingPathComponent("receiver.tmesh")
        try MeshDecimator.serialize(positions:out.positions,faces:out.faces).write(to:source)
        try UVReceiver.makeReceiver(source:source,uv:nil,to:receiver)
        let a = try MeshExporter.read(meshURL:source,textureURL:nil)
        let b = try MeshExporter.read(meshURL:receiver,textureURL:receiver)
        XCTAssertEqual(a.faceCount,b.faceCount)
        XCTAssertTrue(TrellisContract.sameSurface(a,b))
        XCTAssertTrue(b.uvs!.allSatisfy { $0.isFinite && (0...1).contains($0) })
        for (i,j) in zip(a.indices,b.indices) {
            let k=Int(i)*3,l=Int(j)*3
            XCTAssertEqual(Array(a.normals[k..<k+3]),Array(b.normals[l..<l+3]))
        }
        let glb = dir.appendingPathComponent("shape.glb")
        try MeshExporter.export(meshURL:source,texture:nil,format:.glb,to:glb)
        let bytes = try Data(contentsOf:glb)
        XCTAssertEqual(bytes.prefix(4),Data("glTF".utf8))
        XCTAssertEqual(MeshDecimator.triangleCount(at:source),out.faces.count)
    }

    private func corners(_ p: [SIMD3<Float>],_ f: SIMD3<UInt32>) -> [SIMD3<Float>] {
        [p[Int(f.x)],p[Int(f.y)],p[Int(f.z)]]
    }

    private struct Edge: Hashable {
        let a: SIMD3<Float>
        let b: SIMD3<Float>
        init(_ u: SIMD3<Float>,_ v: SIMD3<Float>) {
            if (u.x,u.y,u.z) < (v.x,v.y,v.z) { a=u;b=v } else { a=v;b=u }
        }
    }
    private func boundary(_ p: [SIMD3<Float>],_ f: [SIMD3<UInt32>]) -> Set<Edge> {
        var uses: [Edge:Int] = [:]
        for face in f {
            let t = corners(p,face)
            for i in 0..<3 { uses[Edge(t[i],t[(i+1)%3]),default:0] += 1 }
        }
        return Set(uses.filter { $0.value==1 }.keys)
    }
}
