import Foundation
import MLX
@testable import HunyuanPaintMLX
// Labelled QA. Three branches of the released CFG equation at EXACTLY
// the same x_t. Use the existing frozen noise, do not draw a new sample.
let a=CommandLine.arguments
precondition(a.count==5)
let root=URL(fileURLWithPath:a[1]),w=a[2],frozen=URL(fileURLWithPath:a[3]),out=URL(fileURLWithPath:a[4])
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
let pos=inputs("pos"),p=enc(pos).expandedDimensions(axis:0),pm=stacked(pos).expandedDimensions(axis:0),n=enc(inputs("white-normal")).expandedDimensions(axis:0)
let same=try Data(contentsOf:root.appendingPathComponent("AL.png"))==Data(contentsOf:root.appendingPathComponent("ENVMAP.png"))
for light in (same ? ["AL"]:["AL","ENVMAP"]) {
    let path=root.appendingPathComponent(light+".png").path,ref=enc([prepRGB(path,512)]).expandedDimensions(axis:0)
    let hidden=dino(imagenetNorm(ImageX.checkpointDinoRGB(path)).expandedDimensions(axis:0))
    let (bank,tokens,rope)=wrap.prepare(refLat:ref,dinoHidden:hidden,posmap:pm,H:64,nGen:6)
    let null=PBRWrapper.imageProj(zeros(hidden.shape),main,"image_proj_model_dino")
    eval(Array(bank.values)+[tokens,null,p,n]);MLX.Memory.clearCache()
    for t in [199,499] {
        let data=try Data(contentsOf:frozen.appendingPathComponent("sample-\(t).f32"));precondition(data.count==2*6*64*64*4*4)
        let x=MLXArray(data,[1,2,6,64,64,4],dtype:.float32),tt=MLXArray(Array(repeating:Float(t),count:12))
        for mode in ["full","reference","null"] where light=="AL" || mode != "null" {
            let v=wrap.predict(x,tt,normalLat:n,positionLat:p,ced:mode=="null" ? nil : bank,dino:mode=="full" ? tokens : null,rope:rope,mvaScale:1,refScale:mode=="null" ? 0 : 1)
            let key="\(light)-\(t)-\(mode)";try store(v,key)
            if mode=="full" {
                let base=try Data(contentsOf:frozen.appendingPathComponent("\(light)-224-\(t)-white.f32"))
                let got=try Data(contentsOf:out.appendingPathComponent(key+".f32"));precondition(base==got,"full conditional replay mismatch")
            }
            print(key);fflush(stdout);MLX.Memory.clearCache()
        }
    }
}
