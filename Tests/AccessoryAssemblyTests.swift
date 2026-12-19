import XCTest
import simd

final class AccessoryAssemblyTests: XCTestCase {
    private let tri = AccessoryAssembly.Geometry(positions:[SIMD3(0,0,0),SIMD3(1,0,0),SIMD3(0,1,0)],triangles:[SIMD3(0,1,2)])
    func testExportKeepsTwoIndependentNodesAndTransform() throws {
        var t=AccessoryAssembly.Transform();t.translation=SIMD3(1,2,3);t.rotation=SIMD3(0,0,Float.pi/2);t.scale=0.5
        let data=try AccessoryAssembly.encode(base:tri,accessory:tri,transform:t)
        let len=Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset:12,as:UInt32.self) })
        let json=try XCTUnwrap(try JSONSerialization.jsonObject(with:data.subdata(in:20..<20+len)) as? [String:Any])
        let nodes=try XCTUnwrap(json["nodes"] as? [[String:Any]])
        XCTAssertEqual(nodes.compactMap { $0["name"] as? String },["Personaje","Accesorio"])
        XCTAssertEqual(nodes[1]["translation"] as? [Double],[1,2,3])
        XCTAssertEqual(nodes[1]["scale"] as? [Double],[0.5,0.5,0.5])
        let q=try XCTUnwrap(nodes[1]["rotation"] as? [Double]);XCTAssertEqual(q[2],sqrt(0.5),accuracy:1e-5)
    }
    func testRejectsInvalidScaleAndFaces() throws {
        var t=AccessoryAssembly.Transform();t.scale=0;XCTAssertThrowsError(try AccessoryAssembly.encode(base:tri,accessory:tri,transform:t))
        let bad=AccessoryAssembly.Geometry(positions:tri.positions,triangles:[SIMD3(0,1,99)])
        XCTAssertThrowsError(try AccessoryAssembly.encode(base:bad,accessory:tri,transform:.init()))
    }
    func testReadsModelrSingleMeshGLB() throws {
        let dir=FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:true)
        defer { try? FileManager.default.removeItem(at:dir) }
        let binary=dir.appendingPathComponent("input.mesh"),glb=dir.appendingPathComponent("input.glb")
        try MeshDecimator.serialize(positions:tri.positions,faces:tri.triangles).write(to:binary)
        try MeshExporter.export(meshURL:binary,texture:nil,format:.glb,to:glb)
        let decoded=try AccessoryAssembly.readGLB(glb)
        XCTAssertEqual(decoded.positions,tri.positions); XCTAssertEqual(decoded.triangles,tri.triangles)
    }
    func testTwoNodeExportIsNotMistakenForSingleMeshInput() throws {
        let url=FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at:url) }
        try AccessoryAssembly.encode(base:tri,accessory:tri,transform:.init()).write(to:url)
        XCTAssertThrowsError(try AccessoryAssembly.readGLB(url))
    }

    func testReadMalformedRejected() throws {
        let url=FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at:url) };try Data([0,1,2]).write(to:url)
        XCTAssertThrowsError(try AccessoryAssembly.readGLB(url))
    }
}
