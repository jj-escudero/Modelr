import Foundation
import MLX
@testable import HunyuanPaintMLX
// Native projected vertices and barycentrics. No photo enters the raster.
let args=CommandLine.arguments;precondition(args.count==3)
let m=try Data(contentsOf:URL(fileURLWithPath:args[1])).withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))}
let nv=Int(m[0]),nf=Int(m[1]);precondition(m.count==2+8*nv+3*nf)
let r=MeshRender();r.loadMesh(m[2..<2+3*nv].map(Float.init(bitPattern:)),Array(m.suffix(3*nf)))
let out=URL(fileURLWithPath:args[2]);try FileManager.default.createDirectory(at:out,withIntermediateDirectories:false)
func write<T>(_ a:[T],_ s:String)throws {try a.withUnsafeBytes{try Data($0).write(to:out.appendingPathComponent(s),options:.withoutOverwriting)}}
let tri=MLXArray(r.posIdx,[nf,3]);let views:[(String,Float,Float)]=[("front",0,0),("left",0,90),("back",0,180),("right",0,270),("top",90,0),("bottom",-90,180)]
for (k,e,a) in views {
 let (cam,pc)=r.project(r.vtxPos,e,a)
 try write(pc.asArray(Float.self),k+"-clip.f32");try write(cam.asArray(Float.self),k+"-cam.f32")
 let (ids,ba)=SwiftRaster.rasterize(pc,tri,512)
 try write(ids.asArray(Int32.self),k+"-face.i32");try write(ba.asArray(Float.self),k+"-bary.f32")
}
