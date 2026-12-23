import Foundation
import MLX
@testable import HunyuanPaintMLX
// This is an operator test with the real frozen VAE on one registered tile,
// not a full denoiser run or a material quality judgement.
let a=CommandLine.arguments;guard a.count==5 else{fatalError("PLAN CAPSULE PRIOR WEIGHTS")}
let keys=["front","left","back","right","top","bottom"]
let dir=URL(fileURLWithPath:a[1]),cap=URL(fileURLWithPath:a[2]),prior=URL(fileURLWithPath:a[3])
let guides=keys.filter{FileManager.default.fileExists(atPath:cap.appendingPathComponent($0+".png").path)}
try Device.withDefaultDevice(.cpu) {
    let full=try PhysicalLatentFeedback(dir:dir,cap:cap,prior:prior,keys:keys,guides:guides)
    let tile=full.tiles[0], k=tile.view, y=tile.y, x=tile.x
    let vae=PaintVAE(W(try Weights.loadTorch(a[4]+"/hunyuan3d-paint-v2-0/vae/diffusion_pytorch_model.safetensors",renames:[(".to_out.0.",".to_out.")])))
    let im=prepRGB(prior.appendingPathComponent(keys[k]+"-albedo.png").path,512)
    let patch=im[y*8..<(y+16)*8,x*8..<(x+16)*8,0...].expandedDimensions(axis:0)
    let lat=(vae.encodeMean(patch*2-1)*0.18215).asArray(Float.self)
    var z=[Float](repeating:0,count:2*6*64*64*4)
    for dy in 0..<16 {for dx in 0..<16 {for c in 0..<4 {z[((k*64+y+dy)*64+x+dx)*4+c]=lat[(dy*16+dx)*4+c]}}}
    let shape=[1,2,6,64,64,4],clean=MLXArray(z,shape),v=zeros(shape),sigma:Float=0.5
    var rows=[[String:Any]]()
    let o=PhysicalLatentFeedback(tiles:[tile]).update(v,sample:clean*sqrt(1+sigma*sigma),clean:clean,sigma:sigma,vae:vae,step:99,trace:&rows).asArray(Float.self)
    precondition(rows.count==1 && (rows[0]["lossReduction"] as! Float)>0)
    var count=0;let mask=tile.latentMask.asArray(Float.self)
    for i in o.indices where o[i] != 0 {let c=i/4;let camera=c/4096,yy=c/64%64,xx=c%64
        precondition(camera==k && yy>=y && yy<y+16 && xx>=x && xx<x+16 && mask[(yy-y)*16+xx-x]>0 && o[i].isFinite);count+=1
    }
    precondition(count>0);print("CPU VAE real; changed latent scalars:",count,"out of",o.count,rows)
}
