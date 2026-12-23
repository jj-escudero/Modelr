import Foundation
import MLX
@testable import HunyuanPaintMLX
// Export the same mesh-to-camera correspondences and reference alignment as the app.
// Usage: cameras projectID paintID out. No diffusion or writes to project history.
let args=CommandLine.arguments, fm=FileManager.default
let base=fm.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/Modelr-Multiview")
let rows=try JSONSerialization.jsonObject(with:Data(contentsOf:base.appendingPathComponent("projects.json"))) as! [[String:Any]]
let g=(rows.first{$0["id"] as? String==args[1]}!["generationsRaw"] as! [[String:Any]]).first{$0["id"] as? String==args[2]}!
let dir=base.appendingPathComponent("projects/"+args[1]),out=URL(fileURLWithPath:args[3],isDirectory:true)
guard !fm.fileExists(atPath:out.path) else {fatalError("Use a new folder")}
try fm.createDirectory(at:out,withIntermediateDirectories:false)
let raw=try Data(contentsOf:dir.appendingPathComponent(g["meshFileName"] as! String))
let w=raw.withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))}, nv=Int(w[0]),nf=Int(w[1])
precondition(w.count==2+8*nv+3*nf)
let R=MeshRender()
R.loadMesh(w[2..<2+3*nv].map(Float.init(bitPattern:)),Array(w.suffix(3*nf)))
R.setUV(w[2+6*nv..<2+8*nv].map(Float.init(bitPattern:)),flipV:false)
var refs=g["multiViewImagesRaw"] as? [String:String] ?? [:];refs["front"]=g["inputFileName"] as? String
let n=args.count > 4 ? (Int(args[4]) ?? 0) : 512
precondition([512,1024].contains(n),"Supported diagnostic resolutions: 512, 1024")
let keys=["front","left","back","right","top","bottom"],E:[Float]=[0,0,0,0,90,-90],A:[Float]=[0,90,180,270,0,180]
let tex=prepRGB(dir.appendingPathComponent(g["paintedTextureFileName"] as! String).path,2048)
for i in keys.indices {
 let key=keys[i],e=E[i],a=A[i],f=MLXArray(R.posIdx,[nf,3])
 let (cam,pc)=R.project(R.vtxPos,e,a)
 let (ids,ba)=SwiftRaster.rasterize(pc,f,n)
 let uv=SwiftRaster.interpolate(R.vtxUv,ids,ba,f)
 let geom=concatenated([uv,SwiftRaster.interpolate(cam[0...,2..<3],ids,ba,f),(ids .> 0).asType(.float32).reshaped([n,n,1])],axis:2)
 try geom.asArray(Float.self).withUnsafeBytes{try Data($0).write(to:out.appendingPathComponent(key+".f32"))}
 saveRGB(R.renderTextured(e,a,n,tex),out.appendingPathComponent(key+"-albedo.png").path)
 guard let path=refs[key],let bounds=R.projectedBounds(e,a,n),let ref=ImageX.alignedReference(dir.appendingPathComponent(path).path,size:n,bounds:bounds,silhouette:R.silhouette(e,a,size:256)) else {continue}
 saveRGB(ref.rgb,out.appendingPathComponent(key+"-ref.png").path)
 saveRGB(broadcast(ref.mask,to:[n,n,3]),out.appendingPathComponent(key+"-mask.png").path)
}
