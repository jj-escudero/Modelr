import Foundation
import MLX
@testable import HunyuanPaintMLX

// Recover the actual winning triangle ID, not UV proximity or a filtered depth
// normal. Verify the independently computed mask and depth against each camera.
let args = CommandLine.arguments
precondition(args.count==4,"caras mesh.tmesh CAMERAS OUTPUT")
let fm=FileManager.default, dir=URL(fileURLWithPath:args[2]),out=URL(fileURLWithPath:args[3])
let mesh=try Data(contentsOf:URL(fileURLWithPath:args[1])).withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))}
let nv=Int(mesh[0]),nf=Int(mesh[1]);precondition(mesh.count==2+8*nv+3*nf)
let f=Array(mesh.suffix(3*nf)),R=MeshRender()
R.loadMesh(mesh[2..<2+3*nv].map(Float.init(bitPattern:)),f)
let faces=MLXArray(R.posIdx,[nf,3]);let keys=["front","left","back","right","top","bottom"],E:[Float]=[0,0,0,0,90,-90],A:[Float]=[0,90,180,270,0,180]
precondition(!fm.fileExists(atPath:out.path))
try fm.createDirectory(at:out,withIntermediateDirectories:false)
for i in keys.indices {
 let raw=try Data(contentsOf:dir.appendingPathComponent(keys[i]+".f32"),options:.mappedIfSafe),n=Int(sqrt(Double(raw.count/16)));precondition(n*n*16==raw.count)
 let (cam,pc)=R.project(R.vtxPos,E[i],A[i]);let (ids,ba)=SwiftRaster.rasterize(pc,faces,n)
 let v=cam.asArray(Float.self),id=ids.asArray(Int32.self),z=SwiftRaster.interpolate(cam[0...,2..<3],ids,ba,faces).asArray(Float.self)
 precondition(raw.withUnsafeBytes { buf in
     let obs=buf.bindMemory(to:Float.self)
     return id.indices.allSatisfy{ (id[$0]>0)==(obs[4*$0+3]>0) && abs(z[$0]-obs[4*$0+2])<0.0001 }
 },"Camera and mesh not identical")
 var a=[Float](repeating:0,count:nf+1)
 for t in 0..<nf {
  let k=(0..<3).map{4*Int(f[t*3+$0])}
  let l=(0..<3).map{v[k[1]+$0]-v[k[0]+$0]},r=(0..<3).map{v[k[2]+$0]-v[k[0]+$0]}
  let x=l[1]*r[2]-l[2]*r[1],y=l[2]*r[0]-l[0]*r[2],z=l[0]*r[1]-l[1]*r[0];a[t+1]=abs(z)/max(1e-12,sqrt(x*x+y*y+z*z))
 }
 try id.withUnsafeBytes{try Data($0).write(to:out.appendingPathComponent(keys[i]+".i32"))}
 try a.withUnsafeBytes{try Data($0).write(to:out.appendingPathComponent(keys[i]+"-cos.f32"))}
}
