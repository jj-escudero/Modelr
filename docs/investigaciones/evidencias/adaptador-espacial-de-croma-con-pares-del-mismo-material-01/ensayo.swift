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
let front=cap.appendingPathComponent("front.png").path,paths=Dictionary(uniqueKeysWithValues:keys.dropFirst().map{($0,cap.appendingPathComponent($0+".png").path)})
let rl=PBRWrapper.referenceLatents(front:front,additional:paths,size:512,encode:enc),ds=dino(imagenetNorm(prepRGB(front,518)).expandedDimensions(axis:0))
eval(nl,pl,rl,ds);let (ced,dt,rope)=wrap.prepare(refLat:rl,dinoHidden:ds,posmap:pm,H:64,nGen:6);let dz=zeros(dt.shape)
let delta=stacked(try keys.map{key in let b=try Data(contentsOf:root.appendingPathComponent(key+"-pred.f32"));precondition(b.count==64*64*4*4);return MLXArray(b.withUnsafeBytes{Array($0.bindMemory(to:Float.self))},[64,64,4])});eval(delta)
let (ss,ts)=uniPCSchedule(10);MLXRandom.seed(1714655987);let initLat=MLXRandom.normal([1,2,6,64,64,4]);eval(initLat)
precondition(sig(initLat)=="467d0a979fab32ec262bc0b56278d3bc3ef66a661684e1e5e062d6da39701200")
var lat=initLat;let sched=UniPCScheduler(sigmas:ss,timesteps:ts)
let expected=try JSONSerialization.jsonObject(with:Data(contentsOf:URL(fileURLWithPath:a[4]))) as! [String:[String:String]]
for (i,t) in ts.enumerated(){
 let tt=MLXArray(Array(repeating:Float(t),count:12))
 let vc=wrap.predict(lat,tt,normalLat:nl,positionLat:pl,ced:ced,dino:dt,rope:rope,mvaScale:1,refScale:1),vu=wrap.predict(lat,tt,normalLat:nl,positionLat:pl,ced:nil,dino:dz,rope:rope,mvaScale:1,refScale:0);var v=vu+3*(vc-vu)
 if t==699{
 precondition(sig(lat)==expected["control"]!["state"]! && sig(v)==expected["control"]!["velocity"]!)
 let beta:Float=ss[i]/sqrt(1+ss[i]*ss[i]);v=stacked([v[0...,0]-(0.25/beta)*delta.expandedDimensions(axis:0),v[0...,1]],axis:1)
 precondition(sig(v[0...,1])==expected["control"]!["MRvelocity"]!)
 }
 lat=sched.step(v,t,lat);eval(lat);MLX.Memory.clearCache();print("adaptador",t);fflush(stdout)
}
for c in 0..<2{let img=clip((vae.decode(lat[0,c]/sf)+1)/2,min:0,max:1),data=pngData(concatenated((0..<6).map{img[$0]},axis:1))!,tag=c==0 ? "color":"mr"
 try data.write(to:root.appendingPathComponent("adaptador-"+tag+".png"),options:.withoutOverwriting)}
