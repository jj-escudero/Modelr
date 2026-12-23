import Foundation
import CryptoKit
import MLX
import MLXRandom
@testable import HunyuanPaintMLX
let a=CommandLine.arguments,root=URL(fileURLWithPath:a[1]),cap=URL(fileURLWithPath:a[2]),weights=a[3]
let keys=["front","left","back","right","top","bottom"], sf:Float=0.18215
func sig(_ x:MLXArray)->String{x.asArray(Float.self).withUnsafeBytes{SHA256.hash(data:Data($0)).map{String(format:"%02x",$0)}.joined()}}
func raw(_ f:URL)throws->MLXArray{let d=try Data(contentsOf:f);precondition(d.count==512*512*3*4);return MLXArray(d.withUnsafeBytes{Array($0.bindMemory(to:Float.self))},[512,512,3])}
let vae=PaintVAE(W(try Weights.loadTorch("\(weights)/hunyuan3d-paint-v2-0/vae/diffusion_pytorch_model.safetensors",renames:[(".to_out.0.",".to_out.")])))
let (mainW,dualW)=Weights.splitPBR(try Weights.loadTorch("\(weights)/hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.safetensors"))
let wrap=PBRWrapper(main:mainW,dual:dualW,nPbr:2),dino=Dinov2(W(try Weights.loadTorch("\(weights)/dinov2-giant/model.safetensors")))
func enc(_ imgs:[MLXArray])->MLXArray{vae.encodeMean(stacked(imgs)*2-1)*sf}
let nl=enc(try keys.map{try raw(cap.appendingPathComponent($0+"-n.f32"))}).expandedDimensions(axis:0),pos=try keys.map{try raw(cap.appendingPathComponent($0+"-p.f32"))},pl=enc(pos).expandedDimensions(axis:0),pm=stacked(pos).expandedDimensions(axis:0)
let front=cap.appendingPathComponent("front.png").path,paths=Dictionary(uniqueKeysWithValues:keys.dropFirst().filter{FileManager.default.fileExists(atPath:cap.appendingPathComponent($0+".png").path)}.map{($0,cap.appendingPathComponent($0+".png").path)})
var lats=[enc([prepRGB(front,512)])]
for key in keys.dropFirst() where paths[key] != nil {
 let rawZ=try Data(contentsOf:root.appendingPathComponent(key+"-z.f32"));precondition(rawZ.count==64*64*4*4)
 let fit=MLXArray(rawZ.withUnsafeBytes{Array($0.bindMemory(to:Float.self))},[1,64,64,4])*sf
 lats.append(fit)
}
let rl=concatenated(lats,axis:0).expandedDimensions(axis:0),ds=dino(imagenetNorm(prepRGB(front,518)).expandedDimensions(axis:0))
eval(nl,pl,rl,ds);let (ced,dt,rope)=wrap.prepare(refLat:rl,dinoHidden:ds,posmap:pm,H:64,nGen:6);let dz=zeros(dt.shape)
let trace=try JSONSerialization.jsonObject(with:Data(contentsOf:cap.appendingPathComponent("inicio-recalculado.json"))) as! [String:Any], job=URL(fileURLWithPath:trace["archivedJob"] as! String)
let (ss,ts)=uniPCSchedule(10);MLXRandom.seed(UInt64(trace["seed"] as! String)!);let start=MLXRandom.normal([1,2,6,64,64,4]);eval(start);precondition(sig(start)==trace["noiseSHA256"] as! String)

var lat=start;let sched=UniPCScheduler(sigmas:ss,timesteps:ts)
for t in ts {let tt=MLXArray(Array(repeating:Float(t),count:12))
 let vc=wrap.predict(lat,tt,normalLat:nl,positionLat:pl,ced:ced,dino:dt,rope:rope,mvaScale:1,refScale:1)
 let vu=wrap.predict(lat,tt,normalLat:nl,positionLat:pl,ced:nil,dino:dz,rope:rope,mvaScale:1,refScale:0)
 lat=sched.step(vu+3*(vc-vu),t,lat);eval(lat);MLX.Memory.clearCache();print("codigo",t);fflush(stdout)
}
for c in 0..<2 {let img=clip((vae.decode(lat[0,c]/sf)+1)/2,min:0,max:1),tag=c==0 ? "color":"mr",data=pngData(concatenated((0..<6).map{img[$0]},axis:1))!;try data.write(to:root.appendingPathComponent("codigo-"+tag+".png"),options:.withoutOverwriting)}
