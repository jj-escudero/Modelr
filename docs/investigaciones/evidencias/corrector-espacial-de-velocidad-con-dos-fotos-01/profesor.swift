import Foundation
import MLX
import MLXRandom
@testable import HunyuanPaintMLX
let a=CommandLine.arguments,o=URL(fileURLWithPath:a[1]),weights=a[2],keys=["front","left","back","right","top","bottom"],sf:Float=0.18215
func raw(_ f:URL)throws->MLXArray{let d=try Data(contentsOf:f);precondition(d.count==512*512*3*4);return MLXArray(d.withUnsafeBytes{Array($0.bindMemory(to:Float.self))},[512,512,3])}
func dump(_ z:MLXArray,_ url:URL)throws{try z.asArray(Float.self).withUnsafeBytes{try Data($0).write(to:url,options:.withoutOverwriting)}}
let vae=PaintVAE(W(try Weights.loadTorch("\(weights)/hunyuan3d-paint-v2-0/vae/diffusion_pytorch_model.safetensors",renames:[(".to_out.0.",".to_out.")])))
let (mainW,dualW)=Weights.splitPBR(try Weights.loadTorch("\(weights)/hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.safetensors"))
let wrap=PBRWrapper(main:mainW,dual:dualW,nPbr:2),dino=Dinov2(W(try Weights.loadTorch("\(weights)/dinov2-giant/model.safetensors")))
func enc(_ imgs:[MLXArray])->MLXArray{vae.encodeMean(stacked(imgs)*2-1)*sf}
for (number,name) in ["centauro","moto","tortuga"].enumerated(){
 let root=o.appendingPathComponent(name),md=try JSONSerialization.jsonObject(with:Data(contentsOf:root.appendingPathComponent("procedencia.json"))) as! [String:Any],cap=URL(fileURLWithPath:md["cap"] as! String)
 func image(_ k:String,_ ext:String)->MLXArray{prepRGB(root.appendingPathComponent(k+"-"+ext+".png").path,512)}
 let nl=enc(try keys.map{try raw(cap.appendingPathComponent($0+"-n.f32"))}).expandedDimensions(axis:0),pos=try keys.map{try raw(cap.appendingPathComponent($0+"-p.f32"))},pl=enc(pos).expandedDimensions(axis:0)
 let front=root.appendingPathComponent("front-fuente.png").path,paths=Dictionary(uniqueKeysWithValues:keys.dropFirst().filter{(md["refs"] as! [String]).contains($0)}.map{($0,root.appendingPathComponent($0+"-fuente.png").path)})
 let rl=PBRWrapper.referenceLatents(front:front,additional:paths,size:512,encode:enc),ds=dino(imagenetNorm(prepRGB(front,518)).expandedDimensions(axis:0))
 let (ced,dt,rope)=wrap.prepare(refLat:rl,dinoHidden:ds,posmap:stacked(pos).expandedDimensions(axis:0),H:64,nGen:6);let dz=zeros(dt.shape)
 let clean=stacked(["al","mr"].map{ext in enc(keys.map{image($0,ext)})}).expandedDimensions(axis:0)
 let src=enc(keys.map{k in (md["refs"] as! [String]).contains(k) ? image(k,"fuente") : ones([512,512,3])});try dump(src,root.appendingPathComponent("src.f32"))
 MLXRandom.seed(UInt64(230+number));let noise=MLXRandom.normal(clean.shape);eval(clean,noise)
 let (ss,ts)=uniPCSchedule(10)
 for t in [499,199]{let i=ts.firstIndex(of:t)!,alpha=1/sqrt(1+ss[i]*ss[i]),beta=ss[i]*alpha,s=alpha*clean+beta*noise,truth=alpha*noise-beta*clean,tt=MLXArray(Array(repeating:Float(t),count:12))
 let vc=wrap.predict(s,tt,normalLat:nl,positionLat:pl,ced:ced,dino:dt,rope:rope,mvaScale:1,refScale:1),vu=wrap.predict(s,tt,normalLat:nl,positionLat:pl,ced:nil,dino:dz,rope:rope,mvaScale:1,refScale:0),v=vu+3*(vc-vu),x0=s*alpha-beta*v
 try dump(x0[0,0],root.appendingPathComponent("x0-\(t).f32"));try dump((truth-v)[0,0],root.appendingPathComponent("error-\(t).f32"));print(name,t,alpha,beta);fflush(stdout);MLX.Memory.clearCache()
 }
}
