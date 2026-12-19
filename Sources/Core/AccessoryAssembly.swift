import Foundation
import simd

/// MVP for static, untextured, single-mesh GLBs. Reject unsupported features
/// rather than silently losing materials, animation, transforms or hierarchy.
enum AccessoryAssembly {
    enum Failure: Error, LocalizedError {
        case unsupported(String), malformed
        var errorDescription: String? {
            switch self { case .malformed: return "El GLB está incompleto o no es válido."
            case .unsupported(let why): return "GLB no compatible: \(why)" }
        }
    }
    struct Geometry {
        let positions: [SIMD3<Float>]
        let triangles: [SIMD3<UInt32>]
    }
    struct Transform: Equatable {
        var translation = SIMD3<Float>(repeating: 0)
        /// Intrinsic XYZ rotation in radians (equivalent to qZ * qY * qX).
        var rotation = SIMD3<Float>(repeating: 0)
        var scale: Float = 1
        var quaternion: simd_quatf {
            simd_quatf(angle: rotation.z, axis: SIMD3(0,0,1)) *
            simd_quatf(angle: rotation.y, axis: SIMD3(0,1,0)) *
            simd_quatf(angle: rotation.x, axis: SIMD3(1,0,0))
        }
    }

    static func readGLB(_ url: URL) throws -> Geometry {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        func u32(_ i: Int) throws -> UInt32 {
            guard i >= 0, i <= data.count - 4 else { throw Failure.malformed }
            return UInt32(littleEndian: data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: i, as: UInt32.self) })
        }
        guard data.count >= 20, try u32(0) == 0x46546c67, try u32(4) == 2, Int(try u32(8)) == data.count else { throw Failure.malformed }
        var off = 12, json: [String: Any]?, binary: Data?
        while off <= data.count - 8 {
            let len = Int(try u32(off)), kind = try u32(off+4); off += 8
            guard len >= 0, len <= data.count - off else { throw Failure.malformed }
            let chunk = data.subdata(in: off..<off+len); off += len
            if kind == 0x4e4f534a { json = try JSONSerialization.jsonObject(with: chunk) as? [String: Any] }
            if kind == 0x004e4942 { binary = chunk }
        }
        guard let g = json, let bin = binary,
              let nodes = g["nodes"] as? [[String:Any]], nodes.count == 1,
              let meshes = g["meshes"] as? [[String:Any]], meshes.count == 1,
              let primitives = meshes[0]["primitives"] as? [[String:Any]], primitives.count == 1,
              let views = g["bufferViews"] as? [[String:Any]], let accessors = g["accessors"] as? [[String:Any]] else { throw Failure.unsupported("se requiere un único objeto de malla") }
        guard g["skins"] == nil, g["animations"] == nil, g["images"] == nil, g["materials"] == nil,
              nodes[0]["matrix"] == nil, nodes[0]["translation"] == nil, nodes[0]["rotation"] == nil,
              nodes[0]["scale"] == nil, nodes[0]["children"] == nil, (nodes[0]["mesh"] as? Int) == 0,
              primitives[0]["material"] == nil, primitives[0]["targets"] == nil,
              (primitives[0]["mode"] as? Int ?? 4) == 4 else {
            throw Failure.unsupported("solo geometría estática sin materiales, animación ni transformaciones de nodo")
        }
        guard let attr = primitives[0]["attributes"] as? [String:Any],
              Set(attr.keys).isSubset(of: ["POSITION", "NORMAL"]), let posIndex = attr["POSITION"] as? Int,
              let idxIndex = primitives[0]["indices"] as? Int else { throw Failure.unsupported("atributos de malla no admitidos") }
        func accessor(_ index: Int, type: String, allowed: Set<Int>) throws -> (Int, Int, Int, Int) {
            guard index >= 0, index < accessors.count else { throw Failure.malformed }
            let a = accessors[index]
            guard a["sparse"] == nil, (a["type"] as? String) == type, let ct = a["componentType"] as? Int, allowed.contains(ct),
                  let count = a["count"] as? Int, count > 0, count <= 20_000_000,
                  let vi = a["bufferView"] as? Int, vi >= 0, vi < views.count else { throw Failure.unsupported("formato de datos de malla") }
            let v = views[vi]; guard (v["buffer"] as? Int ?? 0) == 0,
                let size = v["byteLength"] as? Int, size >= 0 else { throw Failure.malformed }
            let start = v["byteOffset"] as? Int ?? 0, within = a["byteOffset"] as? Int ?? 0
            let componentBytes = ct == 5121 ? 1 : (ct == 5123 ? 2 : 4)
            let elementBytes = componentBytes * (type == "VEC3" ? 3 : 1)
            let stride = v["byteStride"] as? Int ?? elementBytes
            guard start >= 0, within >= 0, stride >= elementBytes, start <= bin.count, size <= bin.count-start,
                  within <= size, (count-1) <= (size-within)/stride,
                  (count-1)*stride <= size-within-elementBytes else { throw Failure.malformed }
            return (start+within,count,stride,ct)
        }
        let (p0,pCount,pStride,_) = try accessor(posIndex,type:"VEC3",allowed:[5126])
        let (i0,iCount,iStride,iType) = try accessor(idxIndex,type:"SCALAR",allowed:[5121,5123,5125])
        guard iCount % 3 == 0 else { throw Failure.malformed }
        var p: [SIMD3<Float>] = []; p.reserveCapacity(pCount)
        for i in 0..<pCount {
            let pos = p0+i*pStride
            let xyz: SIMD3<Float> = bin.withUnsafeBytes { raw in SIMD3(
                raw.loadUnaligned(fromByteOffset:pos,as:Float.self), raw.loadUnaligned(fromByteOffset:pos+4,as:Float.self), raw.loadUnaligned(fromByteOffset:pos+8,as:Float.self)) }
            guard xyz.x.isFinite, xyz.y.isFinite, xyz.z.isFinite else { throw Failure.malformed }; p.append(xyz)
        }
        var indices: [UInt32] = []; indices.reserveCapacity(iCount)
        for i in 0..<iCount {
            let pos=i0+i*iStride
            let n: UInt32 = bin.withUnsafeBytes { raw in
                switch iType { case 5121: return UInt32(raw.loadUnaligned(fromByteOffset:pos,as:UInt8.self))
                case 5123: return UInt32(UInt16(littleEndian: raw.loadUnaligned(fromByteOffset:pos,as:UInt16.self)))
                default: return UInt32(littleEndian: raw.loadUnaligned(fromByteOffset:pos,as:UInt32.self)) }
            }
            guard n < pCount else { throw Failure.malformed };indices.append(n)
        }
        var faces: [SIMD3<UInt32>] = []; faces.reserveCapacity(iCount/3)
        for i in stride(from:0,to:iCount,by:3) { faces.append(SIMD3(indices[i],indices[i+1],indices[i+2])) }
        return Geometry(positions:p, triangles:faces)
    }

    static func encode(base: Geometry, accessory: Geometry, transform: Transform) throws -> Data {
        guard transform.scale.isFinite, transform.scale > 0,
              [transform.translation.x,transform.translation.y,transform.translation.z,
               transform.rotation.x,transform.rotation.y,transform.rotation.z].allSatisfy(\.isFinite)
        else { throw Failure.malformed }
        var bin=Data(), views:[[String:Any]]=[], accessors:[[String:Any]]=[], meshes:[[String:Any]]=[]
        for (name, g) in [("Personaje",base),("Accesorio",accessory)] {
            guard !g.positions.isEmpty,!g.triangles.isEmpty,
                  g.positions.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }),
                  g.triangles.allSatisfy({ Int($0.x)<g.positions.count && Int($0.y)<g.positions.count && Int($0.z)<g.positions.count }) else { throw Failure.malformed }
            var lo=SIMD3<Float>(repeating:.greatestFiniteMagnitude), hi=SIMD3<Float>(repeating:-.greatestFiniteMagnitude)
            let posOffset=bin.count
            for p in g.positions { lo=simd_min(lo,p);hi=simd_max(hi,p);append(p.x,to:&bin);append(p.y,to:&bin);append(p.z,to:&bin) }
            let pView=views.count;views.append(["buffer":0,"byteOffset":posOffset,"byteLength":g.positions.count*12,"target":34962])
            let pAcc=accessors.count;accessors.append(["bufferView":pView,"componentType":5126,"count":g.positions.count,"type":"VEC3","min":[lo.x,lo.y,lo.z],"max":[hi.x,hi.y,hi.z]])
            var normals=[SIMD3<Float>](repeating:.zero,count:g.positions.count)
            for f in g.triangles { let i=Int(f.x),j=Int(f.y),k=Int(f.z);let n=simd_cross(g.positions[j]-g.positions[i],g.positions[k]-g.positions[i]);normals[i]+=n;normals[j]+=n;normals[k]+=n }
            let nOffset=bin.count
            for n in normals { let u=simd_length(n)>1e-12 ? simd_normalize(n) : SIMD3<Float>(0,1,0);append(u.x,to:&bin);append(u.y,to:&bin);append(u.z,to:&bin) }
            let nView=views.count;views.append(["buffer":0,"byteOffset":nOffset,"byteLength":g.positions.count*12,"target":34962])
            let nAcc=accessors.count;accessors.append(["bufferView":nView,"componentType":5126,"count":g.positions.count,"type":"VEC3"])
            let iOffset=bin.count
            for f in g.triangles { append(f.x,to:&bin);append(f.y,to:&bin);append(f.z,to:&bin) }
            let iView=views.count;views.append(["buffer":0,"byteOffset":iOffset,"byteLength":g.triangles.count*12,"target":34963])
            let iAcc=accessors.count;accessors.append(["bufferView":iView,"componentType":5125,"count":g.triangles.count*3,"type":"SCALAR"])
            meshes.append(["name":name,"primitives":[["attributes":["POSITION":pAcc,"NORMAL":nAcc],"indices":iAcc]]])
        }
        let q=transform.quaternion, t=transform.translation, s=transform.scale
        let nodes:[[String:Any]]=[["name":"Personaje","mesh":0],["name":"Accesorio","mesh":1,
            "translation":[t.x,t.y,t.z],"rotation":[q.imag.x,q.imag.y,q.imag.z,q.real],"scale":[s,s,s]]]
        let json:[String:Any]=["asset":["version":"2.0","generator":"Modelr accessory prototype"],"scene":0,
            "scenes":[["nodes":[0,1]]],"nodes":nodes,"meshes":meshes,"accessors":accessors,"bufferViews":views,"buffers":[["byteLength":bin.count]]]
        var jsonData=try JSONSerialization.data(withJSONObject:json,options:[.sortedKeys]);while jsonData.count%4 != 0 { jsonData.append(0x20) }
        while bin.count%4 != 0 { bin.append(0) }
        let count=12+8+jsonData.count+8+bin.count;guard count <= Int(UInt32.max) else { throw Failure.malformed }
        var glb=Data();append(UInt32(0x46546c67),to:&glb);append(UInt32(2),to:&glb);append(UInt32(count),to:&glb)
        append(UInt32(jsonData.count),to:&glb);append(UInt32(0x4e4f534a),to:&glb);glb.append(jsonData)
        append(UInt32(bin.count),to:&glb);append(UInt32(0x004e4942),to:&glb);glb.append(bin);return glb
    }
    private static func append(_ v: UInt32,to data:inout Data) { var x=v.littleEndian;withUnsafeBytes(of:&x){data.append(contentsOf:$0)} }
    private static func append(_ v: Float,to data:inout Data) { append(v.bitPattern,to:&data) }
}
