import Foundation
import CShapeGeometry

/// Non-destructive polygon view of a triangulated receiver. Never used by
/// Shape, Paint, the viewer or the existing GLB export.
enum QuadExport {
    struct Polygon {
        let vertices: [UInt32]
        let sourceFaces: [Int]
        let uv: [SIMD2<Float>]
    }
    struct Result {
        let geometry: MeshExporter.MeshData
        let polygons: [Polygon]
        let originalIndices: [UInt32]
        var quadCount: Int { polygons.filter { $0.vertices.count == 4 }.count }
    }

    /// Prefer the original Shape connectivity only when every ordered corner
    /// (position AND normal) agrees exactly with the selected receiver. Legacy
    /// or detached paintings take the conservative receiver-only path.
    static func group(_ receiver: MeshExporter.MeshData,
                      source: MeshExporter.MeshData? = nil) throws -> Result {
        func valid(_ m: MeshExporter.MeshData) -> Bool {
            m.vertCount > 0 && m.faceCount > 0 && m.vertCount <= Int(Int32.max) &&
            m.faceCount <= Int(Int32.max / 3) && m.verts.count == m.vertCount * 3 &&
            m.normals.count == m.vertCount * 3 && m.indices.count == m.faceCount * 3 &&
            m.indices.allSatisfy { Int($0) < m.vertCount } &&
            m.verts.allSatisfy(\.isFinite) && m.normals.allSatisfy(\.isFinite) &&
            (m.uvs.map { $0.count == m.vertCount * 2 && $0.allSatisfy(\.isFinite) } ?? true)
        }
        guard valid(receiver) else { throw MeshExporter.ExportError.unreadable }
        func matches(_ s: MeshExporter.MeshData) -> Bool {
            guard valid(s), s.faceCount == receiver.faceCount else { return false }
            for (a, b) in zip(s.indices, receiver.indices) {
                for k in 0..<3 {
                    let i = Int(a)*3+k, j = Int(b)*3+k
                    if s.verts[i].bitPattern != receiver.verts[j].bitPattern ||
                        s.normals[i].bitPattern != receiver.normals[j].bitPattern { return false }
                }
            }
            return true
        }
        let geo = source.flatMap { matches($0) ? $0 : nil } ?? receiver
        let cornerUV: [Float]? = receiver.uvs.map { uv in receiver.indices.flatMap { [uv[Int($0)*2], uv[Int($0)*2+1]] } }
        var partners = [UInt32](repeating: .max, count: geo.faceCount)
        var quads = [UInt32](repeating: .max, count: geo.faceCount*4)
        func call(_ uv: UnsafePointer<Float>?) -> Int32 {
            modelr_group_quads(geo.verts, geo.normals, UInt32(geo.vertCount), geo.indices,
                               UInt32(geo.faceCount), uv, &partners, &quads)
        }
        let status = cornerUV.map { $0.withUnsafeBufferPointer { call($0.baseAddress) } } ?? call(nil)
        guard status == 0 else { throw MeshExporter.ExportError.unreadable }
        func tri(_ i: Int) -> [UInt32] { Array(geo.indices[3*i..<3*i+3]) }
        func cyclic(_ a: [UInt32], _ b: [UInt32]) -> Bool {
            (0..<3).contains { i in (0..<3).allSatisfy { a[$0] == b[($0+i)%3] } }
        }
        var polys = [Polygon]()
        for f in 0..<geo.faceCount {
            let g = partners[f]
            var vertices = tri(f), faces = [f]
            if g != .max {
                let partner = Int(g)
                guard partner < geo.faceCount, partner != f, partners[partner] == UInt32(f) else {
                    throw MeshExporter.ExportError.unreadable
                }
                if partner < f { continue }
                vertices = Array(quads[4*f..<4*f+4]); faces.append(partner)
                let a = [vertices[0], vertices[1], vertices[2]], b = [vertices[0], vertices[2], vertices[3]]
                guard Set(vertices).count == 4,
                      (cyclic(a, tri(f)) && cyclic(b, tri(partner))) ||
                      (cyclic(b, tri(f)) && cyclic(a, tri(partner))) else { throw MeshExporter.ExportError.unreadable }
            }
            var tex = [SIMD2<Float>]()
            if let cornerUV {
                for v in vertices {
                    var value: SIMD2<Float>?
                    for face in faces {
                        if let k = tri(face).firstIndex(of: v) {
                            let off = 6*face+2*k
                            let uv = SIMD2(cornerUV[off], cornerUV[off+1])
                            if let value, uv != value { throw MeshExporter.ExportError.unreadable }
                            value = uv
                        }
                    }
                    guard let value else { throw MeshExporter.ExportError.unreadable }
                    tex.append(value)
                }
            }
            polys.append(.init(vertices: vertices, sourceFaces: faces, uv: tex))
        }
        return .init(geometry: geo, polygons: polys, originalIndices: geo.indices)
    }

    /// USD ASCII is editable, supports polygon faces and standard USD Preview
    /// Surface PBR, and requires no third-party SDK/runtime. The original source
    /// triangle order is included as custom data; GLB remains the exact
    /// triangulated interchange format. PNG files are copied verbatim.
    static func write(_ receiver: MeshExporter.MeshData, source: MeshExporter.MeshData?, to dest: URL) throws {
        let result = try group(receiver, source: source)
        let geo = result.geometry
        let dir = dest.deletingLastPathComponent()
        // Relative asset tokens cannot contain @ or path separators. Use a safe
        // basename (retaining normal names), never absolute paths.
        let base = dest.deletingPathExtension().lastPathComponent
            .replacingOccurrences(of: "[^a-zA-Z0-9_.-]", with: "_", options: .regularExpression)
        let prefix = base + "_modelr"
        let textured = receiver.uvs != nil
        guard !textured || receiver.texturePNG != nil else { throw MeshExporter.ExportError.unreadable }
        let albedo = prefix + "_albedo.png", mr = prefix + "_mr.png", normal = prefix + "_normal.png"
        func vectors(_ data: [Float], stride: Int) -> String {
            Swift.stride(from: 0, to: data.count, by: stride).map {
                "(" + data[$0..<$0+stride].map { String($0) }.joined(separator: ", ") + ")"
            }.joined(separator: ", ")
        }
        func ints<T: BinaryInteger>(_ a: [T]) -> String { a.map { String($0) }.joined(separator: ", ") }
        let counts = result.polygons.map { $0.vertices.count }
        let originalFaceCounts = result.polygons.map { $0.sourceFaces.count }
        var text = """
        #usda 1.0
        (
            defaultPrim = "Modelr"
            upAxis = "Y"
            metersPerUnit = 1
        )
        def Xform "Modelr" {
            def Mesh "Mesh" (
                prepend apiSchemas = ["MaterialBindingAPI"]
            ) {
                uniform token subdivisionScheme = "none"
                uniform token orientation = "rightHanded"
                point3f[] points = [\(vectors(geo.verts, stride: 3))]
                normal3f[] normals = [\(vectors(geo.normals, stride: 3))] (interpolation = "vertex")
                int[] faceVertexCounts = [\(ints(counts))]
                int[] faceVertexIndices = [\(ints(result.polygons.flatMap(\.vertices)))]
                custom int[] modelr:sourceTriangleIndices = [\(ints(result.originalIndices))]
                custom int[] modelr:sourceFaceCounts = [\(ints(originalFaceCounts))]
                custom int[] modelr:sourceFaceIDs = [\(ints(result.polygons.flatMap(\.sourceFaces)))]
                custom int modelr:quadCount = \(result.quadCount)

        """
        if textured {
            // USD st shares OBJ's bottom-left convention, while the native
            // receiver uses top-left. Original UV bytes stay in GLB.
            let st = result.polygons.flatMap(\.uv).flatMap { [$0.x, 1-$0.y] }
            text += """
                    texCoord2f[] primvars:st = [\(vectors(st, stride: 2))] (interpolation = "faceVarying")
                    rel material:binding = </Modelr/Paint>

            """
        }
        text += "    }\n"
        if textured {
            let mrPresent = receiver.metallicRoughnessPNG != nil
            let normalPresent = receiver.normalPNG != nil
            text += """
                def Material "Paint" {
                    token outputs:surface.connect = </Modelr/Paint/Surface.outputs:surface>
                    def Shader "Surface" {
                        uniform token info:id = "UsdPreviewSurface"
                        color3f inputs:diffuseColor.connect = </Modelr/Paint/Albedo.outputs:rgb>
                        token outputs:surface

            """
            text += mrPresent ? """
                        float inputs:roughness.connect = </Modelr/Paint/MR.outputs:g>
                        float inputs:metallic.connect = </Modelr/Paint/MR.outputs:b>

            """ : "            float inputs:roughness = 1\n            float inputs:metallic = 0\n"
            if normalPresent { text += "            normal3f inputs:normal.connect = </Modelr/Paint/Normal.outputs:rgb>\n" }
            text += """
                    }
                    def Shader "UV" {
                        uniform token info:id = "UsdPrimvarReader_float2"
                        token inputs:varname = "st"
                        float2 outputs:result
                    }

            """
            func sampler(_ name: String, _ file: String, _ color: String, normal: Bool = false) -> String {
                """
                    def Shader "\(name)" {
                        uniform token info:id = "UsdUVTexture"
                        asset inputs:file = @./\(file)@
                        token inputs:sourceColorSpace = "\(color)"
                        token inputs:wrapS = "repeat"
                        token inputs:wrapT = "repeat"
                        float2 inputs:st.connect = </Modelr/Paint/UV.outputs:result>
                \(normal ? "        float4 inputs:scale = (2, 2, 2, 1)\n        float4 inputs:bias = (-1, -1, -1, 0)\n" : "")        float3 outputs:rgb
                        float outputs:g
                        float outputs:b
                    }

                """
            }
            text += sampler("Albedo", albedo, "sRGB")
            if mrPresent { text += sampler("MR", mr, "raw") }
            if normalPresent { text += sampler("Normal", normal, "raw", normal: true) }
            text += "    }\n"
            try receiver.texturePNG?.write(to: dir.appendingPathComponent(albedo), options: .atomic)
            try receiver.metallicRoughnessPNG?.write(to: dir.appendingPathComponent(mr), options: .atomic)
            try receiver.normalPNG?.write(to: dir.appendingPathComponent(normal), options: .atomic)
        }
        text += "}\n"
        try text.write(to: dest, atomically: true, encoding: .utf8)
    }
}
