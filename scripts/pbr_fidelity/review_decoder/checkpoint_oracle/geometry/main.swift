import Foundation
import MLX
@testable import HunyuanPaintMLX
// Material proposal input only. Never replace mesh normals, bake normals, or MR.
let path=URL(fileURLWithPath:CommandLine.arguments[1]),out=URL(fileURLWithPath:CommandLine.arguments[2])
let raw=try Data(contentsOf:path).withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))}
let nv=Int(raw[0]),nf=Int(raw[1]);precondition(raw.count==2+8*nv+3*nf && nf>0)
let r=MeshRender();r.loadMesh(raw[2..<2+3*nv].map(Float.init(bitPattern:)),Array(raw.suffix(3*nf)))
let v=r.vtxPos.asArray(Float.self),idx=r.posIdx
var normal=[Float](repeating:0,count:nf*3)
for t in 0..<nf {
 let a=3*Int(idx[t*3]),b=3*Int(idx[t*3+1]),c=3*Int(idx[t*3+2])
 let e=SIMD3(v[b]-v[a],v[b+1]-v[a+1],v[b+2]-v[a+2]),f=SIMD3(v[c]-v[a],v[c+1]-v[a+1],v[c+2]-v[a+2])
 let n=SIMD3(e.y*f.z-e.z*f.y,e.z*f.x-e.x*f.z,e.x*f.y-e.y*f.x);let len=max(1e-12,(n.x*n.x+n.y*n.y+n.z*n.z).squareRoot())
 for k in 0..<3 {normal[t*3+k]=(n[k]/len+1)*0.5}
}
let tri=MLXArray(idx,[nf,3]),nt=MLXArray(normal,[nf,3])
let views:[(String,Float,Float)]=[("front",0,0),("left",0,90),("back",0,180),("right",0,270),("top",90,0),("bottom",-90,180)]
func emit<T>(_ arr:[T],_ name:String)throws {try arr.withUnsafeBytes{try Data($0).write(to:out.appendingPathComponent(name),options:.withoutOverwriting)}}
for (view,e,a) in views {
 for s in [512,2048] {try autoreleasepool{
 let (smooth,pos)=r.renderControl(e,a,s);let (_,pc)=r.project(r.vtxPos,e,a)
 let (ids,_)=SwiftRaster.rasterize(pc,tri,s)
 let flat=MLX.where((ids .> 0).expandedDimensions(axis:2),take(nt,maximum(ids-1,0),axis:0),MLXArray(Float(1)))
 for (kind,img) in [("n",smooth),("f",flat),("p",pos)] {
 let name=view+"-"+kind+"-"+String(s)
 if s==512 {try emit(img.asArray(Float.self),name+".f32")}
 else {try emit(clip(img*255,min:0,max:255).asType(.uint8).asArray(UInt8.self),name+".u8")}
 }
 }}
}
