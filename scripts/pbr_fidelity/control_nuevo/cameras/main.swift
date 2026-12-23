import Foundation
import MLX
@testable import HunyuanPaintMLX
// Export the same mesh-to-camera correspondences and reference alignment as the app.
// Usage: cameras projectID paintID out. No diffusion or writes to project history.
let args=CommandLine.arguments, fm=FileManager.default
guard [8,10].contains(args.count), let n = Int(args[3]), (512...2048).contains(n), n.isMultiple(of:128) else {
    FileHandle.standardError.write(Data("cameras JOB NEW_OUTPUT SIZE FRONT LEFT BACK RIGHT [TOP BOTTOM]; SIZE=512...2048 by 128\n".utf8))
    exit(2)
}
let job=URL(fileURLWithPath:args[1],isDirectory:true),out=URL(fileURLWithPath:args[2],isDirectory:true)
guard !fm.fileExists(atPath:out.path) else {fatalError("Use a new folder")}

let refs=Dictionary(uniqueKeysWithValues:zip(["front","left","back","right","top","bottom"],args[4...]))
let raw=try Data(contentsOf:job.appendingPathComponent("mesh.tmesh"))
try fm.createDirectory(at:out,withIntermediateDirectories:false)
let w=raw.withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))}, nv=Int(w[0]),nf=Int(w[1])
precondition(w.count==2+8*nv+3*nf)
let R=MeshRender()
R.loadMesh(w[2..<2+3*nv].map(Float.init(bitPattern:)),Array(w.suffix(3*nf)))
R.setUV(w[2+6*nv..<2+8*nv].map(Float.init(bitPattern:)),flipV:false)
let keys=["front","left","back","right","top","bottom"],E:[Float]=[0,0,0,0,90,-90],A:[Float]=[0,90,180,270,0,180]
let tex=prepRGB(job.appendingPathComponent("albedo.png").path,2048)
for i in keys.indices {
 let key=keys[i],e=E[i],a=A[i],f=MLXArray(R.posIdx,[nf,3])
 let (cam,pc)=R.project(R.vtxPos,e,a)
 let (ids,ba)=SwiftRaster.rasterize(pc,f,n)
 let uv=SwiftRaster.interpolate(R.vtxUv,ids,ba,f)
 let geom=concatenated([uv,SwiftRaster.interpolate(cam[0...,2..<3],ids,ba,f),(ids .> 0).asType(.float32).reshaped([n,n,1])],axis:2)
 try geom.asArray(Float.self).withUnsafeBytes{try Data($0).write(to:out.appendingPathComponent(key+".f32"))}
 saveRGB(R.renderTextured(e,a,n,tex),out.appendingPathComponent(key+"-albedo.png").path)
 guard let path=refs[key],let bounds=R.projectedBounds(e,a,n),let ref=ImageX.alignedReference(path,size:n,bounds:bounds,silhouette:R.silhouette(e,a,size:256)) else {continue}
 saveRGB(ref.rgb,out.appendingPathComponent(key+"-ref.png").path)
 saveRGB(broadcast(ref.mask,to:[n,n,3]),out.appendingPathComponent(key+"-mask.png").path)
}
