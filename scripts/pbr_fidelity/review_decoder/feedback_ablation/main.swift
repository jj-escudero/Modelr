import Foundation
import MLX
@testable import HunyuanPaintMLX
// Ablation: optimize clean parent VAE crops without UNet diffusion, then persist
// only paired decoded differences. Never use as an unverified material.
let args=CommandLine.arguments;let whole=args.last=="--whole-context";precondition(args.count==(whole ? 7 : 6))
let keys=["front","left","back","right","top","bottom"]
let dir=URL(fileURLWithPath:args[1]),cap=URL(fileURLWithPath:args[2]),prior=URL(fileURLWithPath:args[3]),out=URL(fileURLWithPath:args[5])
try FileManager.default.createDirectory(at:out,withIntermediateDirectories:false)
try Device.withDefaultDevice(.cpu) {
    let full=try PhysicalLatentFeedback(dir:dir,cap:cap,prior:prior,keys:keys,guides:keys.filter{FileManager.default.fileExists(atPath:cap.appendingPathComponent($0+".png").path)})
    let vae=PaintVAE(W(try Weights.loadTorch(args[4]+"/hunyuan3d-paint-v2-0/vae/diffusion_pytorch_model.safetensors",renames:[(".to_out.0.",".to_out.")])))
    var trace=[[String:Any]]()
    for tile in full.tiles {
        let k=tile.view,y=tile.y,x=tile.x,name=keys[k]
        let image=prepRGB(prior.appendingPathComponent(name+"-albedo.png").path,512)
        let lat=vae.encodeMean((image*2-1).expandedDimensions(axis:0))*0.18215
        let actual=lat.asArray(Float.self);var raw=[Float](repeating:0,count:12*64*64*4)
        raw.replaceSubrange(k*64*64*4..<(k+1)*64*64*4,with:actual)
        let shape=[1,2,6,64,64,4],clean=MLXArray(raw,shape),v=zeros(shape),sigma:Float=0.5
        let s=sigma/sqrt(1+sigma*sigma);var rows=[[String:Any]]()
        let corrected=PhysicalLatentFeedback(tiles:[tile]).update(v,sample:clean*sqrt(1+sigma*sigma),clean:clean,sigma:sigma,vae:vae,step:0,trace:&rows)
        let z=lat[0...,y..<y+16,x..<x+16,0...], change=corrected[0,0,k,y..<y+16,x..<x+16,0...].expandedDimensions(axis:0)
        let delta=((vae.decode((z-s*change)/0.18215)-vae.decode(z/0.18215))*0.5).asArray(Float.self)
        precondition(delta.count==128*128*3 && delta.allSatisfy{$0.isFinite})
        try delta.withUnsafeBytes{try Data($0).write(to:out.appendingPathComponent(name+"-delta.f32"),options:.withoutOverwriting)}
        if whole {
            // Same trained VAE, latent edit, surrounding parent and support.
            // Only the context used by the decoder differs from the tile arm.
            let field=corrected[0,0,k].expandedDimensions(axis:0)
            let base=vae.decode(lat/0.18215)
            eval(base)
            let response=((vae.decode((lat-s*field)/0.18215)-base)*0.5).asArray(Float.self)
            precondition(response.count==512*512*3 && response.allSatisfy{$0.isFinite})
            try response.withUnsafeBytes{try Data($0).write(to:out.appendingPathComponent(name+"-context512.f32"),options:.withoutOverwriting)}
            rows[0]["decodedFrameSize"]=512
        }
        rows[0]["key"]=name;trace+=rows;print(name,rows[0]);fflush(stdout);MLX.Memory.clearCache()
    }
    try JSONSerialization.data(withJSONObject:trace,options:[.prettyPrinted,.sortedKeys]).write(to:out.appendingPathComponent("trace.json"),options:.withoutOverwriting)
}
