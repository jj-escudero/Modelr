import XCTest

final class TrellisContractTests: XCTestCase {
    func testCardinalReferences() throws {
        var refs = Dictionary(uniqueKeysWithValues: ["front","left","back","right"].map { ($0, URL(fileURLWithPath: "/tmp/\($0).png")) })
        XCTAssertEqual(try TrellisContract.imageArguments(refs),
                       ["--image","/tmp/front.png","--view","/tmp/left.png:90:0","--view","/tmp/back.png:180:0","--view","/tmp/right.png:270:0"])
        refs["top"] = URL(fileURLWithPath: "/tmp/top.png")
        XCTAssertEqual(try TrellisContract.imageArguments(refs).count, 8)
        refs["bottom"] = URL(fileURLWithPath: "/tmp/bottom.png")
        XCTAssertEqual(Array(try TrellisContract.imageArguments(refs).suffix(4)),
                       ["--view","/tmp/top.png:0:90","--view","/tmp/bottom.png:0:-90"])
        refs["left"] = nil
        XCTAssertThrowsError(try TrellisContract.imageArguments(refs))
    }
    func testOrderedSurfaceMatchIgnoresOnlyAtlasSeams() {
        func mesh(_ vertices: [Float], _ faces: [UInt32], normals: [Float]? = nil) -> MeshExporter.MeshData {
            .init(vertCount: vertices.count / 3, faceCount: faces.count / 3,
                  verts: vertices, normals: normals ?? Array(repeating: [Float(0),0,1], count: vertices.count/3).flatMap { $0 }, uvs: nil, indices: faces,
                  rawVerts: Data(), rawNormals: Data(), rawUVs: nil, rawFaces: Data(),
                  texturePNG: nil, metallicRoughnessPNG: nil, normalPNG: nil)
        }
        let source = mesh([0,0,0, 1,0,0, 0,1,0, 0,0,1], [0,1,2, 0,2,3])
        let target = mesh([0,0,0, 1,0,0, 0,1,0, 0,0,0, 0,1,0, 0,0,1], [0,1,2, 3,4,5])
        XCTAssertTrue(TrellisContract.sameOrderedSurface(source, target))
        let changed = mesh([0,0,0, 1,0,0, 0,1,0, 0,0,0, 0,1,0, 0,0,2], [0,1,2, 3,4,5])
        XCTAssertFalse(TrellisContract.sameOrderedSurface(source, changed))
        XCTAssertFalse(TrellisContract.sameOrderedSurface(source, mesh(source.verts, [0,1,2])))
        XCTAssertFalse(TrellisContract.sameOrderedSurface(source, mesh(source.verts, [0,2,1,0,2,3])))
        XCTAssertFalse(TrellisContract.sameOrderedSurface(source, mesh(source.verts, [0,2,3,0,1,2])))
        XCTAssertFalse(TrellisContract.sameOrderedSurface(source, mesh(source.verts, [0,1,2,0,2,3], normals: Array(repeating: 0.5, count: source.verts.count))))
    }

    func testOnlyTwoNativePaintEnginesAreSelectable() {
        XCTAssertEqual(PaintModel.allCases.map(\.modelID), [.paintTrellis, .paintSMD])
        XCTAssertEqual(ModelCatalog.all.filter { $0.id.kind == .paint }.map(\.id), [.paintTrellis, .paintSMD])
        let base = ModelCatalog.model(.paintTrellis).files
        let fast = ModelCatalog.model(.paintSMD).files
        XCTAssertEqual(base.dropLast(), fast.dropLast())
        XCTAssertNotEqual(base.last, fast.last)
        var state = AppState.ready()
    }

    func testNativeProgress() {
        let p = TrellisContract.progress("      [flow] [###.................]  2/12 204.9s ~1025s left")
        XCTAssertEqual(p?.0, 2)
        XCTAssertEqual(p?.1, 12)
        XCTAssertNil(TrellisContract.progress("[flow] 12 steps, 72 forwards"))
        XCTAssertEqual(TrellisContract.progress("[flow] [#####...............]  1/4 55s")?.1, 4)
    }
}
