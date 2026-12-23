import Foundation
import MLX
@testable import HunyuanPaintMLX

// Standalone QA helper for the existing six orthographic PBR cameras (not an app target).
let args = CommandLine.arguments
precondition(args.count == 6, "helper prepare|observations|bake mesh.tmesh workdir viewSize atlasSize")
let mode=args[1], dir=URL(fileURLWithPath:args[3],isDirectory:true)
let n=Int(args[4])!, t=Int(args[5])!
let raw=try Data(contentsOf:URL(fileURLWithPath:args[2]))
let w=raw.withUnsafeBytes { Array($0.bindMemory(to:UInt32.self)) }
precondition(w.count>=2)
let nv=Int(w[0]), nf=Int(w[1])
precondition(nv>0 && nf>0 && w.count==2+8*nv+3*nf)
let faces=Array(w.suffix(3*nf));precondition(faces.max()! < UInt32(nv))
let r=MeshRender()
r.loadMesh(w[2..<2+3*nv].map(Float.init(bitPattern:)),faces)
r.setUV(w[2+6*nv..<2+8*nv].map(Float.init(bitPattern:)),flipV:false)
let e:[Float]=[0,0,0,0,90,-90], a:[Float]=[0,90,180,270,0,180], wt:[Float]=[1,0.1,0.5,0.1,0.05,0.05]
func dump<U>(_ data:[U],_ name:String)throws {
    try data.withUnsafeBytes {try Data($0).write(to:dir.appendingPathComponent(name))}
}
if mode=="prepare" {
    let f=MLXArray(r.posIdx,[nf,3])
    for i in e.indices {
        let (cam,pc)=r.project(r.vtxPos,e[i],a[i])
        let (fi,ba)=SwiftRaster.rasterize(pc,f,n)
        let channels=[SwiftRaster.interpolate(r.vtxPos,fi,ba,f),SwiftRaster.interpolate(r.worldVN,fi,ba,f),
                      SwiftRaster.interpolate(cam[0...,2..<3],fi,ba,f),(fi .> 0).asType(.float32).reshaped([n,n,1])]
        try dump(concatenated(channels,axis:2).asArray(Float.self),"view\(i).bin")
    }
    let (pos,norm,used)=r.uvRasterize(t)
    let ids=used.asArray(Bool.self).enumerated().compactMap{$0.element ? Int32($0.offset) : nil}
    try dump(ids,"index.bin")
    for (name,field) in [("pos",pos),("nrm",norm)] {
        try dump(take(field.reshaped([-1,3]),MLXArray(ids),axis:0).asArray(Float.self),name+".bin")
    }
 } else if mode=="observations" {
    // Reconstruct visibility using the actual bake, without inference or fake decoder colours.
    let indexData=try Data(contentsOf:dir.appendingPathComponent("index.bin"))
    let ids=indexData.withUnsafeBytes { Array($0.bindMemory(to:Int32.self)) }
    let indices=MLXArray(ids)
    let zeros6=e.map { _ in MLX.zeros([n,n,3]) }
    var writeError:Error?
    let (_,coverage)=r.bakeMulti([zeros6],e,a,textureSize:t,weights:wt,centeredSamples:true,observation:{ i,y,x,w,surface in
        if writeError != nil {return}
        let samples=stacked([y,x,w.reshaped([-1])].map { take($0,indices,axis:0) },axis:1)
        do {try dump(samples.asArray(Float.self),"obs"+String(i)+".bin")} catch {writeError=error}
    })
    if let writeError {throw writeError}
    try dump(coverage.asType(.uint8).asArray(UInt8.self),"coverage.bin")
} else {
    precondition(mode=="bake")
    let tiles=["original","corrected"].map { folder in e.indices.map { prepRGB(dir.appendingPathComponent("\(folder)/\($0).png").path,n) } }
    let (maps,cov)=r.bakeMulti(tiles,e,a,textureSize:t,weights:wt,centeredSamples:true)
    for (i,map) in maps.enumerated() {
        saveRGB(MeshRender.inpaint(map,cov),dir.appendingPathComponent("bake\(i).png").path)
    }
    try dump(cov.asType(.uint8).asArray(UInt8.self),"coverage.bin")
}
