import Foundation
import CryptoKit
import ImageIO
import MLX
@testable import HunyuanPaintMLX

struct Input: Decodable { let references:[String:String], denseMesh:String? }
func error(_ s:String) -> NSError {NSError(domain:"NativeReviewCameras",code:1,userInfo:[NSLocalizedDescriptionKey:s])}
func digest(_ data:Data) -> String {SHA256.hash(data:data).map{String(format:"%02x",$0)}.joined()}
func run() throws {
    var args=CommandLine.arguments
    let fm=FileManager.default
    let associatedAlpha = args.last=="--associated-alpha"
    if associatedAlpha {args.removeLast()}
    guard args.count==5, let n=Int(args[4]), [512,768,1024,1280,1536].contains(n)
    else {throw error("usage: native-review-cameras PARENT_DIR REQUEST.json NEW_CAMDIR SIZE (512/768/1024/1280/1536) [--associated-alpha]")}
    let parent=URL(fileURLWithPath:args[1]), request=try Data(contentsOf:URL(fileURLWithPath:args[2]))
    let q=try JSONDecoder().decode(Input.self,from:request)
    guard q.denseMesh==nil else {throw error("denseMesh registration not supported; refusing target-only calibration")}
    let keys=["front","left","back","right","top","bottom"], elevations:[Float]=[0,0,0,0,90,-90], azimuths:[Float]=[0,90,180,270,0,180]
    guard Set(keys.prefix(4)).isSubset(of:q.references.keys),Set(q.references.keys).isSubset(of:keys),
          q.references.values.allSatisfy({$0.hasPrefix("/") && fm.isReadableFile(atPath:$0)})
    else {throw error("Missing or unreadable registered cardinal/optional guide")}
    let dest=URL(fileURLWithPath:args[3],isDirectory:true)
    guard !fm.fileExists(atPath:dest.path) else {throw error("Destination already exists")}
    let raw=try Data(contentsOf:parent.appendingPathComponent("mesh.tmesh"))
    guard raw.count>=8,raw.count.isMultiple(of:4) else {throw error("Truncated tmesh")}
    let w=raw.withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))},nv=Int(w[0]),nf=Int(w[1])
    guard nv>0,nf>0,w.count==2+8*nv+3*nf else {throw error("Invalid tmesh header")}
    let v=w[2..<2+3*nv].map(Float.init(bitPattern:)),uv=w[2+6*nv..<2+8*nv].map(Float.init(bitPattern:)),faces=Array(w.suffix(3*nf))
    guard v.allSatisfy(\.isFinite),uv.allSatisfy({(0...1).contains($0)}),faces.allSatisfy({Int($0)<nv}) else {throw error("Invalid mesh values")}
    let albedo=parent.appendingPathComponent("albedo.png")
    guard let src=CGImageSourceCreateWithURL(albedo as CFURL,nil), let image=CGImageSourceCreateImageAtIndex(src,0,nil), image.width==image.height,image.width>=2 else {throw error("Invalid parent texture")}
    let R=MeshRender();R.loadMesh(v,faces);R.setUV(uv,flipV:false)
    let texture=prepRGB(albedo.path,image.width), f=MLXArray(R.posIdx,[nf,3])
    let out=dest.deletingLastPathComponent().appendingPathComponent(".native-cameras-"+UUID().uuidString)
    try fm.createDirectory(at:out,withIntermediateDirectories:false)
    defer {if fm.fileExists(atPath:out.path) {try? fm.removeItem(at:out)}}
    func write(_ image:MLXArray,_ name:String) throws {
        guard let d=pngData(image) else {throw error("PNG encode: "+name)}
        try d.write(to:out.appendingPathComponent(name),options:.withoutOverwriting)
    }
    var hashes=[String:String]()
    for (i,key) in keys.enumerated() {
        let e=elevations[i],a=azimuths[i],(cam,pc)=R.project(R.vtxPos,e,a)
        let (ids,ba)=SwiftRaster.rasterize(pc,f,n)
        let geom=concatenated([SwiftRaster.interpolate(R.vtxUv,ids,ba,f),SwiftRaster.interpolate(cam[0...,2..<3],ids,ba,f),(ids .> 0).asType(.float32).reshaped([n,n,1])],axis:2)
        try geom.asArray(Float.self).withUnsafeBytes{try Data($0).write(to:out.appendingPathComponent(key+".f32"),options:.withoutOverwriting)}
        try write(R.renderTextured(e,a,n,texture),key+"-albedo.png")
        if let path=q.references[key] {
            guard let b=R.projectedBounds(e,a,n),let ref=ImageX.alignedReference(path,size:n,bounds:b,silhouette:R.silhouette(e,a,size:256),associatedAlpha:associatedAlpha)
            else {throw error("Supplied "+key+" cutout cannot be aligned")}
            try write(ref.rgb,key+"-ref.png");try write(broadcast(ref.mask,to:[n,n,3]),key+"-mask.png")
            hashes[key]=digest(try Data(contentsOf:URL(fileURLWithPath:path)))
        }
    }
    var meta:[String:Any]=["schema":1,"size":n,"views":keys,"guideSHA256":hashes,"meshSHA256":digest(raw),"albedoSHA256":digest(try Data(contentsOf:albedo)),"requestSHA256":digest(request),"rasterConvention":"swift-raster-endpoints-v1","geometryLayout":"little-endian float32 HWC: U,V,camera Z,target visibility"]
    if associatedAlpha {meta["photoSampling"]="associated-alpha-v1"}
    try JSONSerialization.data(withJSONObject:meta,options:[.sortedKeys,.prettyPrinted]).write(to:out.appendingPathComponent("registration.json"))
    try fm.moveItem(at:out,to:dest)
}
do {try run()} catch {FileHandle.standardError.write(Data((error.localizedDescription+"\n").utf8));exit(2)}
