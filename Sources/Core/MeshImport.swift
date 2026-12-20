import Foundation
import simd

/// Validated static-mesh import for painting. Original files are never modified.
/// One GLB mesh/primitive (TRS baked into positions); OBJ groups are merged into one atlas.
/// UVs are stored in glTF/Modelr top-left convention; OBJ V is flipped on import.
enum MeshImport {
    struct Geometry: Sendable {
        let positions: [SIMD3<Float>]
        let faces: [SIMD3<UInt32>]
        let uvs: [SIMD2<Float>]?
        var uvData: Data? {
            guard let uvs else { return nil }
            var data = Data()
            for uv in uvs { for value in [uv.x, uv.y] {
                var bits = value.bitPattern.littleEndian
                withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
            } }
            return data
        }
    }

    enum Failure: LocalizedError {
        case malformed(String)
        case unsupported(String)
        var errorDescription: String? {
            switch self {
            case .malformed(let why): return "Invalid mesh: \(why)"
            case .unsupported(let why): return "Unsupported mesh: \(why)"
            }
        }
    }

    static func read(_ url: URL) throws -> Geometry {
        let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0
        guard size > 0, size <= 512 * 1024 * 1024 else { throw Failure.unsupported("mesh file must be smaller than 512 MB") }
        let geom: Geometry
        switch url.pathExtension.lowercased() {
        case "obj": geom = try obj(String(contentsOf: url, encoding: .utf8))
        case "glb": geom = try glb(Data(contentsOf: url, options: .mappedIfSafe))
        default: throw Failure.unsupported("choose a static OBJ or GLB")
        }
        guard !geom.positions.isEmpty, !geom.faces.isEmpty,
              geom.positions.count <= 5_000_000, geom.faces.count <= 5_000_000,
              geom.positions.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }),
              geom.faces.allSatisfy({ Int(max($0.x, max($0.y, $0.z))) < geom.positions.count &&
                  $0.x != $0.y && $0.y != $0.z && $0.x != $0.z }) else {
            throw Failure.malformed("empty, oversized or invalid triangle data")
        }
        // Out-of-range, partial or degenerate UVs cannot be safely baked as one
        // atlas. The geometry is still usable with automatic UV generation.
        let uv = geom.uvs.flatMap { u -> [SIMD2<Float>]? in
            guard u.count == geom.positions.count,
                  u.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.x >= 0 && $0.x <= 1 && $0.y >= 0 && $0.y <= 1 }),
                  geom.faces.allSatisfy({ f in
                      let a = u[Int(f.y)] - u[Int(f.x)], b = u[Int(f.z)] - u[Int(f.x)]
                      return abs(a.x*b.y - a.y*b.x) > 1e-12
                  }) else { return nil }
            return u
        }
        return Geometry(positions: geom.positions, faces: geom.faces, uvs: uv)
    }

    private struct Corner: Hashable { let vertex: Int; let uv: Int? }
    static func obj(_ text: String) throws -> Geometry {
        var source: [SIMD3<Float>] = [], uvSource: [SIMD2<Float>] = []
        var polygons: [[Corner]] = []
        func index(_ token: Substring, count: Int) throws -> Int {
            guard let n = Int(token), n != 0, n >= -count, n <= count else {
                throw Failure.malformed("OBJ index out of range")
            }
            return n > 0 ? n-1 : count+n
        }
        for raw in text.split(whereSeparator: \.isNewline) {
            let code = raw.split(separator: "#", maxSplits: 1, omittingEmptySubsequences: false)[0]
            let t = code.split(whereSeparator: \.isWhitespace)
            guard let name = t.first else { continue }
            if name == "v" {
                guard t.count >= 4, let x = Float(t[1]), let y = Float(t[2]), let z = Float(t[3]),
                      x.isFinite, y.isFinite, z.isFinite else { throw Failure.malformed("OBJ vertex") }
                source.append(SIMD3(x,y,z))
            } else if name == "vt" {
                guard t.count >= 3, let u = Float(t[1]), let v = Float(t[2]),
                      u.isFinite, v.isFinite else { throw Failure.malformed("OBJ UV") }
                uvSource.append(SIMD2(u,1-v))
            } else if name == "f" {
                guard t.count >= 4 else { throw Failure.malformed("OBJ face") }
                // Triangles/quads are supported; larger polygons must be triangulated in Blender.
                guard t.count <= 5 else { throw Failure.unsupported("triangulate OBJ faces with more than 4 corners first") }
                polygons.append(try t.dropFirst().map { token in
                    let fields = token.split(separator: "/", omittingEmptySubsequences: false)
                    guard !fields.isEmpty else { throw Failure.malformed("OBJ face corner") }
                    let v = try index(fields[0], count: source.count)
                    let uv = fields.count > 1 && !fields[1].isEmpty ? try index(fields[1], count: uvSource.count) : nil
                    return Corner(vertex: v, uv: uv)
                })
            }
        }
        let hasUV = !polygons.isEmpty && polygons.allSatisfy { $0.allSatisfy { $0.uv != nil } }
        var vertices: [SIMD3<Float>] = [], uv: [SIMD2<Float>] = [], faces: [SIMD3<UInt32>] = []
        var remap: [Corner: UInt32] = [:]
        for poly in polygons {
            let indices = poly.map { original -> UInt32 in
                let c = hasUV ? original : Corner(vertex: original.vertex, uv: nil)
                if let i = remap[c] { return i }
                let i = UInt32(vertices.count); remap[c] = i
                vertices.append(source[c.vertex])
                if let u = c.uv { uv.append(uvSource[u]) }
                return i
            }
            for i in 1..<(indices.count-1) { faces.append(SIMD3(indices[0],indices[i],indices[i+1])) }
        }
        return Geometry(positions: vertices, faces: faces, uvs: hasUV ? uv : nil)
    }

    static func glb(_ data: Data) throws -> Geometry {
        func uint(_ bytes: Data, _ i: Int) throws -> UInt32 {
            guard i >= 0, i <= bytes.count-4 else { throw Failure.malformed("truncated GLB") }
            return UInt32(littleEndian: bytes.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: i, as: UInt32.self) })
        }
        guard data.count >= 20, try uint(data,0) == 0x46546c67, try uint(data,4) == 2,
              Int(try uint(data,8)) == data.count else { throw Failure.malformed("GLB header") }
        var cursor = 12, json: [String:Any]?, binary: Data?
        while cursor <= data.count-8 {
            let n = Int(try uint(data,cursor)), kind = try uint(data,cursor+4); cursor += 8
            guard n <= data.count-cursor else { throw Failure.malformed("GLB chunk range") }
            let chunk = data.subdata(in: cursor..<cursor+n); cursor += n
            if kind == 0x4e4f534a { json = try JSONSerialization.jsonObject(with: chunk) as? [String:Any] }
            if kind == 0x004e4942 { binary = chunk }
        }
        guard cursor == data.count, let g = json, let bin = binary,
              let meshes = g["meshes"] as? [[String:Any]], meshes.count == 1,
              let prims = meshes[0]["primitives"] as? [[String:Any]], prims.count == 1,
              let nodes = g["nodes"] as? [[String:Any]], nodes.count == 1,
              (nodes[0]["mesh"] as? Int) == 0, nodes[0]["children"] == nil,
              let accessors = g["accessors"] as? [[String:Any]],
              let views = g["bufferViews"] as? [[String:Any]] else {
            throw Failure.unsupported("GLB must contain one static mesh object and one primitive; join objects/apply materials in Blender")
        }
        let prim = prims[0], node = nodes[0]
        guard g["skins"] == nil, g["animations"] == nil, node["skin"] == nil,
              prim["targets"] == nil, (prim["mode"] as? Int ?? 4) == 4,
              prim["extensions"] == nil, let attrs = prim["attributes"] as? [String:Any],
              let pIndex = attrs["POSITION"] as? Int else { throw Failure.unsupported("no rig, animation, morphs, compressed geometry or non-triangle GLB") }
        func access(_ i: Int, type: String, elements: Int, allowed: Set<Int>) throws -> (offset: Int, count: Int, stride: Int, component: Int) {
            guard accessors.indices.contains(i) else { throw Failure.malformed("accessor index") }
            let a = accessors[i]
            guard a["sparse"] == nil, a["type"] as? String == type,
                  let ct = a["componentType"] as? Int, allowed.contains(ct),
                  let count = a["count"] as? Int, count > 0, count <= 15_000_000,
                  let vi = a["bufferView"] as? Int, views.indices.contains(vi) else { throw Failure.unsupported("GLB accessor format") }
            let v = views[vi]
            let start = v["byteOffset"] as? Int ?? 0, within = a["byteOffset"] as? Int ?? 0
            let bytes = ct == 5121 ? 1 : (ct == 5123 ? 2 : 4)
            let element = bytes*elements, stride = v["byteStride"] as? Int ?? element
            guard (v["buffer"] as? Int ?? 0) == 0, let length = v["byteLength"] as? Int,
                  start >= 0, start <= bin.count, length >= 0, length <= bin.count-start,
                  within >= 0, within <= length, stride >= element,
                  length-within >= element, (count-1) <= (length-within-element)/stride else {
                throw Failure.malformed("GLB accessor range")
            }
            return (start+within,count,stride,ct)
        }
        func float(_ i: Int) throws -> Float { Float(bitPattern: try uint(bin,i)) }
        let pos = try access(pIndex,type:"VEC3",elements:3,allowed:[5126])
        func vec(_ key: String, count: Int, default fallback: [Float]) throws -> [Float] {
            guard let raw = node[key] else { return fallback }
            guard let a = raw as? [Double], a.count == count, a.allSatisfy(\.isFinite) else { throw Failure.malformed("GLB node transform") }
            let v = a.map(Float.init)
            guard v.allSatisfy(\.isFinite) else { throw Failure.malformed("GLB node transform") }
            return v
        }
        let matrix: simd_float4x4
        if node["matrix"] != nil {
            let m = try vec("matrix",count:16,default:[])
            matrix = simd_float4x4(columns:(SIMD4(m[0],m[1],m[2],m[3]), SIMD4(m[4],m[5],m[6],m[7]), SIMD4(m[8],m[9],m[10],m[11]), SIMD4(m[12],m[13],m[14],m[15])))
        } else {
            let t = try vec("translation",count:3,default:[0,0,0])
            let r = try vec("rotation",count:4,default:[0,0,0,1])
            let s = try vec("scale",count:3,default:[1,1,1])
            let q = simd_quatf(ix:r[0],iy:r[1],iz:r[2],r:r[3])
            guard simd_length(q.vector) > 1e-8 else { throw Failure.malformed("GLB rotation") }
            var m = simd_float4x4(simd_normalize(q))
            m.columns.0 *= s[0]; m.columns.1 *= s[1]; m.columns.2 *= s[2]
            m.columns.3 = SIMD4(t[0],t[1],t[2],1); matrix = m
        }
        guard abs(matrix.columns.0.w) < 1e-6, abs(matrix.columns.1.w) < 1e-6,
              abs(matrix.columns.2.w) < 1e-6, abs(matrix.columns.3.w-1) < 1e-6,
              simd_determinant(matrix).isFinite, abs(simd_determinant(matrix)) > 1e-12 else {
            throw Failure.unsupported("singular or non-affine GLB transform")
        }
        let positions: [SIMD3<Float>] = try (0..<pos.count).map { i in
            let o = pos.offset+i*pos.stride
            let p = matrix * SIMD4(try float(o),try float(o+4),try float(o+8),1)
            return SIMD3(p.x,p.y,p.z)
        }
        let indices: [UInt32]
        if let idx = prim["indices"] as? Int {
            let a = try access(idx,type:"SCALAR",elements:1,allowed:[5121,5123,5125])
            indices = try (0..<a.count).map { i in
                let o = a.offset+i*a.stride
                switch a.component {
                case 5121: return UInt32(bin[o])
                case 5123: return UInt32(bin[o]) | UInt32(bin[o+1])<<8
                default: return try uint(bin,o)
                }
            }
        } else { indices = (0..<pos.count).map(UInt32.init) }
        guard indices.count % 3 == 0, indices.allSatisfy({ Int($0) < pos.count }) else { throw Failure.malformed("GLB triangles") }
        let reverse = simd_determinant(matrix) < 0
        let faces = stride(from:0,to:indices.count,by:3).map { i in
            SIMD3(indices[i],indices[i+(reverse ? 2 : 1)],indices[i+(reverse ? 1 : 2)])
        }
        var uvs: [SIMD2<Float>]?
        if let idx = attrs["TEXCOORD_0"] as? Int,
           let a = try? access(idx,type:"VEC2",elements:2,allowed:[5126]), a.count == pos.count {
            uvs = try (0..<a.count).map { i in let o = a.offset+i*a.stride; return SIMD2(try float(o),try float(o+4)) }
        }
        return Geometry(positions: positions, faces: faces, uvs: uvs)
    }
}
