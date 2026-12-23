import Foundation
import MLX
@testable import HunyuanPaintMLX
// Reproject the *exported* normals through the exact same raster/barycentrics.
// The Paint coordinate transform has determinant -1 and leaves triangle indices
// unchanged. Cross products transform by det(T) T = (x, -z, y), not by T.
// This produces an optional diagnostic control, not a change to bake or mesh.
let args=CommandLine.arguments;precondition(args.count==3 || (args.count==4 && args[3]=="--vertices-only"))
let m=try Data(contentsOf:URL(fileURLWithPath:args[1])).withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))}
let nv=Int(m[0]),nf=Int(m[1]);precondition(m.count==2+8*nv+3*nf && nv>0 && nf>0)
let v=m[2..<2+3*nv].map(Float.init(bitPattern:)),norm=m[2+3*nv..<2+6*nv].map(Float.init(bitPattern:))
var n=[Float]();n.reserveCapacity(3*nv)
for i in 0..<nv {
 let x=norm[3*i],y=norm[3*i+1],z=norm[3*i+2],len=sqrt(x*x+y*y+z*z)
 precondition(len.isFinite && abs(len-1)<0.002)
 n.append(x/len);n.append(-z/len);n.append(y/len)
}
let r=MeshRender();r.loadMesh(v,Array(m.suffix(3*nf)))
let tri=MLXArray(r.posIdx,[nf,3]),nt=MLXArray(n,[nv,3]),out=URL(fileURLWithPath:args[2])
try FileManager.default.createDirectory(at:out,withIntermediateDirectories:false)
func emit(_ x:MLXArray,_ name:String)throws {let a=x.asArray(Float.self);try a.withUnsafeBytes{try Data($0).write(to:out.appendingPathComponent(name+".f32"),options:.withoutOverwriting)}}
// A material-space QA can insert this field into a disposable GLB. The
// transformed directions are converted back to the original glTF frame.
let nativeVN=r.worldVN.asArray(Float.self)
var modelFrame=[Float](); modelFrame.reserveCapacity(nativeVN.count)
for i in 0..<nv {
    modelFrame.append(nativeVN[3*i]);modelFrame.append(nativeVN[3*i+2]);modelFrame.append(-nativeVN[3*i+1])
}
try emit(MLXArray(modelFrame), "control-vertices")
if args.count==4 { exit(0) }
let views:[(String,Float,Float)]=[("front",0,0),("left",0,90),("back",0,180),("right",0,270),("top",90,0),("bottom",-90,180)]
for (k,e,a) in views {
 let (old,pos)=r.renderControl(e,a,512),pc=r.project(r.vtxPos,e,a).clip
 let (face,bary)=SwiftRaster.rasterize(pc,tri,512)
 // Like renderControl, interpolate normalized vertex directions without
 // normalizing the fragment a second time. No moved camera or antialias change.
 let x=SwiftRaster.interpolate(nt,face,bary,tri)
 let encoded=MLX.where((face .> 0).expandedDimensions(axis:2),clip((x+1)*0.5,min:0,max:1),MLXArray(Float(1)))
 try emit(old,k+"-original");try emit(pos,k+"-position");try emit(encoded,k+"-exported")
}
