import XCTest

final class QuadExportTests: XCTestCase {
    private var dir: URL!
    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }
    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: dir) }

    private func mesh(_ name: String, p: [Float], n: [Float]? = nil, f: [UInt32], uv: [Float]? = nil) throws -> URL {
        var d = Data()
        func append<T>(_ a: [T]) { a.withUnsafeBytes { d.append(contentsOf: $0) } }
        append([Int32(p.count/3), Int32(f.count/3)])
        append(p); append(n ?? Array(repeating: [Float(0),0,1], count: p.count/3).flatMap { $0 })
        if let uv { append(uv) }; append(f)
        let path = dir.appendingPathComponent(name); try d.write(to: path); return path
    }

    private let square: [Float] = [0,0,0, 1,0,0, 1,1,0, 0,1,0]
    private let faces: [UInt32] = [0,1,2, 0,2,3]

    func testPlanarQuadAndOriginalDiagonal() throws {
        let path = try mesh("shape.mesh", p: square, f: faces)
        let m = try MeshExporter.read(meshURL: path, textureURL: nil)
        let a = try QuadExport.group(m)
        let b = try QuadExport.group(m)
        XCTAssertEqual(a.quadCount, 1)
        XCTAssertEqual(a.polygons.first?.sourceFaces, [0,1])
        XCTAssertEqual(a.originalIndices, faces)
        XCTAssertEqual(a.polygons.map(\.vertices), b.polygons.map(\.vertices))
        let q = try XCTUnwrap(a.polygons.first?.vertices)
        XCTAssertEqual(Set([q[0], q[2]]), Set([0,2]))
        XCTAssertEqual(a.geometry.rawVerts, m.rawVerts)
        XCTAssertEqual(a.geometry.rawNormals, m.rawNormals)
    }

    func testUVSeamGuardAndCompatibleSplitVertices() throws {
        let path = try mesh("shape.mesh", p: square, f: faces)
        let shape = try MeshExporter.read(meshURL: path, textureURL: nil)
        let p: [Float] = [0,0,0, 1,0,0, 1,1,0, 0,0,0, 1,1,0, 0,1,0]
        let t = dir.appendingPathComponent("albedo.png"); try MeshExporterTests.tinyPNG.write(to: t)
        let indices: [UInt32] = [0,1,2,3,4,5]
        for seam in [false, true] {
            let uv: [Float] = [0,0, 1,0, 1,1, seam ? 0.1 : 0,0, 1,1, 0,1]
            let target = try mesh("paint.tmesh", p: p, f: indices, uv: uv)
            let rec = try MeshExporter.read(meshURL: target, textureURL: t)
            let result = try QuadExport.group(rec, source: shape)
            XCTAssertEqual(result.quadCount, seam ? 0 : 1)
            XCTAssertEqual(result.originalIndices, faces)
            for poly in result.polygons {
                for (vertex, value) in zip(poly.vertices, poly.uv) {
                    for f in poly.sourceFaces {
                        let corner = (0..<3).first(where: { faces[f*3+$0] == vertex })
                        if let corner {
                            XCTAssertEqual(value, SIMD2(uv[(f*3+corner)*2], uv[(f*3+corner)*2+1]))
                        }
                    }
                }
            }
        }
    }

    func testInvalidDegenerateAndNonManifoldAreNotPaired() throws {
        let bad = try mesh("bad.mesh", p: square, f: [0,1,9])
        XCTAssertThrowsError(try QuadExport.group(MeshExporter.read(meshURL: bad, textureURL: nil)))
        for f: [UInt32] in [[0,0,1, 0,1,2], [0,1,2,0,2,3,0,2,1], [0,1,2,0,3,2]] {
            let m = try mesh("degenerate.mesh", p: square, f: f)
            XCTAssertEqual(try QuadExport.group(MeshExporter.read(meshURL: m, textureURL: nil)).quadCount, 0)
        }
    }

    func testLegacyMismatchingShapeUsesReceiverAndKeepsMaps() throws {
        let src = try mesh("shape.mesh", p: square, f: faces)
        let n: [Float] = [0,0,-1, 0,0,-1, 0,0,-1, 0,0,-1]
        let m = try mesh("legacy.tmesh", p: square, n: n, f: faces, uv: [0,0,1,0,1,1,0,1])
        let tex = dir.appendingPathComponent("a.png"), mr = dir.appendingPathComponent("mr.png"), normal = dir.appendingPathComponent("n.png")
        try MeshExporterTests.tinyPNG.write(to: tex); try MeshExporterTests.tinyMRPNG.write(to: mr); try MeshExporterTests.tinyPNG.write(to: normal)
        let data = try MeshExporter.read(meshURL: m, textureURL: tex)
        let groups = try QuadExport.group(data, source: MeshExporter.read(meshURL: src, textureURL: nil))
        XCTAssertEqual(groups.geometry.rawNormals, data.rawNormals)
        let out = dir.appendingPathComponent("legacy.usda")
        let before = try Data(contentsOf: m)
        try MeshExporter.export(meshURL: m, texture: tex, metallicRoughness: mr, normal: normal, format: .usda, to: out, sourceShape: src)
        let usd = try String(contentsOf: out, encoding: .utf8)
        XCTAssertTrue(usd.contains("subdivisionScheme = \"none\""))
        XCTAssertTrue(usd.contains("MR.outputs:g"))
        XCTAssertTrue(usd.contains("MR.outputs:b"))
        XCTAssertTrue(usd.contains("Normal.outputs:rgb"))
        XCTAssertTrue(usd.contains("faceVertexCounts = [4]"))
        XCTAssertEqual(try Data(contentsOf: dir.appendingPathComponent("legacy_modelr_albedo.png")), try Data(contentsOf: tex))
        XCTAssertEqual(try Data(contentsOf: dir.appendingPathComponent("legacy_modelr_mr.png")), try Data(contentsOf: mr))
        XCTAssertEqual(try Data(contentsOf: dir.appendingPathComponent("legacy_modelr_normal.png")), try Data(contentsOf: normal))
        XCTAssertEqual(try Data(contentsOf: m), before)
    }

    func testApprovedOriginalShapeCapsIfProvided() throws {
        guard let root = ProcessInfo.processInfo.environment["MODELR_STEP6F_FIXTURES"] else {
            throw XCTSkip("Provide local STEP6F dense fixtures")
        }
        let rootURL = URL(fileURLWithPath: root, isDirectory: true)
        for (asset, cap) in [("moto",4000),("centauro",4000),("tortuga",3500),("traje",3500),("orco",3500)] {
            let folder = rootURL.appendingPathComponent(asset)
            let expected = try XCTUnwrap(MeshDecimator.parse(Data(contentsOf: folder.appendingPathComponent("shape.mesh"))))
            let dense = try XCTUnwrap(MeshDecimator.parse(Data(contentsOf: folder.appendingPathComponent("dense.mesh"))))
            let start = Date()
            let result = try MeshDecimator.limit(positions: dense.positions, faces: dense.faces, maximum: cap)
            XCTAssertEqual(result.positions, expected.positions, asset)
            XCTAssertEqual(result.faces, expected.faces, asset)
            print("STEP6F cap \(asset): \(dense.faces.count) → \(result.faces.count) triangles; \(Date().timeIntervalSince(start))s")
        }
    }

    /// Optional local E2E fixtures: the approved 6F source mesh, receiver and
    /// maps; no model weights or large benchmark fixtures in the repository.
    func testApprovedStep6FIfProvided() throws {
        guard let root = ProcessInfo.processInfo.environment["MODELR_STEP6F_FIXTURES"] else {
            throw XCTSkip("Set TEST_RUNNER_MODELR_STEP6F_FIXTURES to prepared local fixture root")
        }
        let url = URL(fileURLWithPath: root, isDirectory: true)
        for asset in ["moto", "centauro", "tortuga", "traje", "orco"] {
            let d = url.appendingPathComponent(asset, isDirectory: true)
            let s = d.appendingPathComponent("shape.mesh"), r = d.appendingPathComponent("receiver.tmesh")
            let al = d.appendingPathComponent("albedo.png"), mr = d.appendingPathComponent("mr.png")
            let gold = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: d.appendingPathComponent("grouping-verified.json"))) as? [String:Any])
            let expected = try XCTUnwrap(gold["faces"] as? [[UInt32]])
            let faces = try XCTUnwrap(gold["source_triangles"] as? [[Int]])
            let start = Date()
            let source = try MeshExporter.read(meshURL: s, textureURL: nil)
            let receiver = try MeshExporter.read(meshURL: r, textureURL: al, metallicRoughnessURL: mr)
            let grouped = try QuadExport.group(receiver, source: source)
            XCTAssertEqual(grouped.polygons.map(\.vertices), expected, asset)
            XCTAssertEqual(grouped.polygons.map(\.sourceFaces), faces, asset)
            XCTAssertEqual(grouped.originalIndices, source.indices)
            try MeshExporter.export(meshURL: r, texture: al, metallicRoughness: mr, format: .usda,
                                    to: d.appendingPathComponent("native.usda"), sourceShape: s)
            try MeshExporter.export(meshURL: r, texture: al, metallicRoughness: mr, format: .glb,
                                    to: d.appendingPathComponent("native.glb"))
            XCTAssertEqual(try Data(contentsOf: d.appendingPathComponent("native_modelr_albedo.png")), try Data(contentsOf: al))
            XCTAssertEqual(try Data(contentsOf: d.appendingPathComponent("native_modelr_mr.png")), try Data(contentsOf: mr))
            print("STEP6F \(asset): \(grouped.quadCount) quads; group/exports \(Date().timeIntervalSince(start))s")
        }
    }
}
