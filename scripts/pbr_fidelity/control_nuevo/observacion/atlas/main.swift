import Foundation
import MLX
@testable import HunyuanPaintMLX
let a=CommandLine.arguments;precondition(a.count==3)
let dir=URL(fileURLWithPath:a[1]),out=URL(fileURLWithPath:a[2])
precondition(!FileManager.default.fileExists(atPath:out.path))
let w=try Data(contentsOf:dir.appendingPathComponent("mesh.tmesh")).withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))}
let nv=Int(w[0]),nf=Int(w[1]);precondition(w.count==2+8*nv+3*nf)
let uv=MLXArray(w[2+6*nv..<2+8*nv].map(Float.init(bitPattern:)),[nv,2])
let v=concatenated([uv*2-1,zeros([nv,1]),ones([nv,1])],axis:1)
let R=MeshRender();R.loadMesh(w[2..<2+3*nv].map(Float.init(bitPattern:)),Array(w.suffix(3*nf)))
let f=MLXArray(R.posIdx,[nf,3]);let (ids,ba)=SwiftRaster.rasterize(v,f,2048)
let I=ids.asArray(Int32.self);let ix=try Data(contentsOf:dir.appendingPathComponent("index.bin")).withUnsafeBytes{Array($0.bindMemory(to:Int32.self))}
let active=I.indices.filter{I[$0]>0}.map(Int32.init);precondition(ix==active,"UV orientation/coverage mismatch")
let check=SwiftRaster.interpolate(R.vtxPos,ids,ba,f).reshaped([-1,3]);let pp=take(check,MLXArray(ix),axis:0).asArray(Float.self)
let ok=try Data(contentsOf:dir.appendingPathComponent("pos.bin")).withUnsafeBytes{buf in
  let orig=buf.bindMemory(to:Float.self);return orig.count==pp.count && pp.indices.allSatisfy{abs(pp[$0]-orig[$0])<0.0001}}
precondition(ok,"Mismatched position/layout");let own=ix.map{I[Int($0)]-1}
try own.withUnsafeBytes{try Data($0).write(to:out)}
