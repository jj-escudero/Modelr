// CPU regression fixtures for the real .mesh -> atlas -> .tmesh I/O path.
import Foundation
@testable import HunyuanPaintMLX
import simd

let dir = URL(fileURLWithPath: CommandLine.arguments[1])
func file(_ s: String) -> URL { dir.appendingPathComponent(s) }
func words(_ w: [UInt32]) -> Data { w.map(\.littleEndian).withUnsafeBytes { Data($0) } }
func xyz(_ a: [Float], _ i: Int) -> [Float] { Array(a[3*i..<3*i+3]) }
let v: [Float] = [0,0,0, 1,0,0, 0,1,0, 0,0,1, 0,0,0, -1,0,0, 0,-1,0]
// A tetrahedron (UV cuts forced), plus a separate triangle coincident at its first corner.
let f: [UInt32] = [0,2,1, 0,1,3, 0,3,2, 1,2,3, 4,5,6]
let n: [Float] = [1,0,0, 0,1,0, 0,0,1, -1,0,0, 0,-1,0, 0,0,-1, 0.6,0.8,0]
let pipe = PaintPipeline(weightsRoot: "/no-weights")
func shape(_ ns: [Float]) -> Data {
    words([7,5] + v.map(\.bitPattern) + ns.map(\.bitPattern) + f)
}
let u = file("fixture.mesh"), uv = file("fixture.uv")
try shape(n).write(to: u)
try words([Float](repeating: 0.5, count: 14).map(\.bitPattern)).write(to: uv)
let mesh = PaintEngine.loadShapeMesh(u)!
precondition(mesh.authoredNormals == n && PaintEngine.loadShapeMesh(u, retainNormals: false)!.authoredNormals == nil)
let atlas = pipe.atlasGeometry(mesh)!
let ids = atlas.sourceIDs!
precondition(Set(ids).count < ids.count && Set(ids) == Set(0..<UInt32(7)))
for (i,id) in ids.enumerated() {
    precondition(xyz(atlas.normals,i) == xyz(n,Int(id)) && xyz(atlas.vertices,i) == xyz(v,Int(id)))
}
let keep = pipe.atlasGeometry(PaintEngine.loadShapeMesh(u, uvURL: uv)!)!
precondition(keep.sourceIDs == nil && keep.vertices == v && keep.normals == n && keep.faces == f)
let final = file("final.tmesh"), repair = file("repair.tmesh")
try PaintMeshWriter.write(vertices: atlas.vertices, faces: atlas.faces, uvs: atlas.uv, normals: atlas.normals, to: final)
try PaintMeshWriter.write(vertices: atlas.vertices, faces: atlas.faces, uvs: atlas.uv, to: repair)
let a = try Data(contentsOf: final), b = try Data(contentsOf: repair), lo = 8 + atlas.vertices.count * 4, hi = lo + atlas.normals.count * 4
precondition(a[lo..<hi] == words(atlas.normals.map(\.bitPattern)) && a[lo..<hi] != b[lo..<hi])
precondition(a[..<lo] == b[..<lo] && a[hi...] == b[hi...])
// A frozen historical repair fixture (positive Z), independent of the rewritten writer.
let tri: [Float] = [0,0,0, 1,0,0, 0,1,0], triUV: [Float] = [0,0, 1,0, 0,1]
let refNormals: [Float] = [0,0,1, 0,0,1, 0,0,1]
let legacy = file("legacy-repair.tmesh")
try PaintMeshWriter.write(vertices:tri, faces:[0,1,2], uvs:triUV, to:legacy)
let bytes = try Data(contentsOf:legacy)
let expected = words([3,1] + (tri + refNormals + triUV).map(\.bitPattern) + [0,1,2])
precondition(bytes == expected)

// A known fallback at index 0 from its three incident faces: (-1,-1,-1)/sqrt(3).
let d = Float(-1 / sqrt(3.0))
let missing = pipe.atlasGeometry(LoadedMesh(vertices:v,faces:f))!
for (i,id) in missing.sourceIDs!.enumerated() where id == 0 {
    precondition(xyz(missing.normals,i).allSatisfy{ abs($0 - d) < 1e-6 })
}
var corrupt = n; corrupt[0] = .nan; corrupt[3] = 0; corrupt[4] = 0; corrupt[5] = 0
try shape(corrupt).write(to: u)
let mixed = pipe.atlasGeometry(PaintEngine.loadShapeMesh(u)!)!
for (i,id) in mixed.sourceIDs!.enumerated() {
    precondition(xyz(mixed.normals,i) == (id < 2 ? xyz(missing.normals,missing.sourceIDs!.firstIndex(of:id)!) : xyz(n,Int(id))))
}
let wrongLength = pipe.atlasGeometry(LoadedMesh(vertices:v,faces:f,uvs:keep.uv,authoredNormals:[1,2]))!
precondition(xyz(wrongLength.normals,0).allSatisfy{ abs($0 - d) < 1e-6 })
let degenerate = pipe.atlasGeometry(LoadedMesh(vertices:[0,0,0],faces:[0,0,0],uvs:[0,0]))!
precondition(degenerate.normals == [0,0,1])
precondition(pipe.atlasGeometry(LoadedMesh(vertices:v,faces:[0,1,99])) == nil)
try shape(n).dropLast().write(to: u)
precondition(PaintEngine.loadShapeMesh(u) == nil)
try words([Float.nan.bitPattern]).write(to: uv)
try shape(n).write(to: u)
precondition(PaintEngine.loadShapeMesh(u,uvURL:uv) == nil)
var rejected = false
do { try PaintMeshWriter.write(vertices:v,faces:f,uvs:keep.uv,normals:[0],to:file("bad.tmesh")) }
catch { rejected = true }
precondition(rejected && !FileManager.default.fileExists(atPath:file("bad.tmesh").path))
print("PASS: real xatlas seams, coincident hard corners, authored identity UV, final vs repair byte boundary, source-topology fallback, mixed bad normals, degenerate normals, malformed geometry/UV/output.")
