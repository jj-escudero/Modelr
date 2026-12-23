import Foundation
import MLX
@testable import HunyuanPaintMLX
// Labelled-checkpoint probe only. No Paint result/texture writer. All eight
// conditions share the same six clean VAE means and Gaussian. Truth enters the
// corruption and scoring, NEVER the reference bank or DINO. No unconditional
// CFG: the quantity supervised by the published trainer is conditional v.
let a=CommandLine.arguments
precondition(a.count==4)
let root=URL(fileURLWithPath:a[1]),w=a[2],out=URL(fileURLWithPath:a[3])
try FileManager.default.createDirectory(at:out,withIntermediateDirectories:false)
func store(_ x:MLXArray,_ name:String)throws {
    let v=x.asArray(Float.self);precondition(v.allSatisfy{$0.isFinite})
    try v.withUnsafeBytes{try Data($0).write(to:out.appendingPathComponent(name+".f32"),options:.withoutOverwriting)}
}
let vae=PaintVAE(W(try Weights.loadTorch(w+"/hunyuan3d-paint-v2-0/vae/diffusion_pytorch_model.safetensors",renames:[(".to_out.0.",".to_out.")])))
let (main,dual)=Weights.splitPBR(try Weights.loadTorch(w+"/hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.safetensors"))
let wrap=PBRWrapper(main:main,dual:dual,nPbr:2),dino=Dinov2(W(try Weights.loadTorch(w+"/dinov2-giant/model.safetensors")))
func enc(_ x:[MLXArray])->MLXArray {vae.encodeMean(stacked(x)*2-1)*Float(0.18215)}
func inputs(_ k:String)->[MLXArray] {(0..<6).map {prepRGB(root.appendingPathComponent(String(format:"%03d-", $0)+k+".png").path,512)}}
let pos=inputs("pos"),p=enc(pos).expandedDimensions(axis:0),pm=stacked(pos).expandedDimensions(axis:0)
let orig=enc(inputs("normal")).expandedDimensions(axis:0),white=enc(inputs("white-normal")).expandedDimensions(axis:0)
let clean=stacked([enc(inputs("albedo")),enc(inputs("mr"))]).expandedDimensions(axis:0)
precondition(clean.shape==[1,2,6,64,64,4])
MLXRandom.seed(231201);let noise=MLXRandom.normal(clean.shape)
eval(clean,noise,p,orig,white);try store(clean,"clean");try store(noise,"noise");MLX.Memory.clearCache()
let (sigmas,times)=uniPCSchedule(10)
// Source labels are not evidence of different illumination. Fixture preparation
// exports RGB PNGs deterministically; the scorer also compares decoded pixels.
let samePhoto = try Data(contentsOf:root.appendingPathComponent("AL.png")) == Data(contentsOf:root.appendingPathComponent("ENVMAP.png"))
for light in (samePhoto ? ["AL"] : ["AL","ENVMAP"]) {
    let path=root.appendingPathComponent(light+".png").path,ref=enc([prepRGB(path,512)]).expandedDimensions(axis:0)
    for resolution in [224,518] {
        let photo=resolution==224 ? ImageX.checkpointDinoRGB(path) : prepRGB(path,518)
        let hidden=dino(imagenetNorm(photo).expandedDimensions(axis:0))
        let (bank,tokens,rope)=wrap.prepare(refLat:ref,dinoHidden:hidden,posmap:pm,H:64,nGen:6)
        eval(Array(bank.values)+[tokens]);MLX.Memory.clearCache()
        for t in [199,499] {
            let sig=sigmas[times.firstIndex(of:t)!],alpha:Float=1/sqrt(1+sig*sig),s=alpha*sig
            let sample=alpha*clean+s*noise,gt=alpha*noise-s*clean,tt=MLXArray(Array(repeating:Float(t),count:12))
            if light=="AL" && resolution==224 {try store(gt,"target-\(t)");try store(sample,"sample-\(t)")}
            for (name,n) in [("grey",orig),("white",white)] {
                let v=wrap.predict(sample,tt,normalLat:n,positionLat:p,ced:bank,dino:tokens,rope:rope,mvaScale:1,refScale:1)
                precondition(v.shape==clean.shape);try store(v,"\(light)-\(resolution)-\(t)-\(name)")
                print(light,resolution,t,name);fflush(stdout);MLX.Memory.clearCache()
            }
        }
    }
}
