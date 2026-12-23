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
let md=try JSONSerialization.jsonObject(with:Data(contentsOf:root.appendingPathComponent("procedencia.json"))) as! [String:Any],present=Set(md["refs"] as! [String])
let front=cap.appendingPathComponent("front.png").path,paths=Dictionary(uniqueKeysWithValues:keys.dropFirst().filter{present.contains($0)}.map{($0,cap.appendingPathComponent($0+".png").path)})
let rl=PBRWrapper.referenceLatents(front:front,additional:paths,size:512,encode:enc),ds=dino(imagenetNorm(prepRGB(front,518)).expandedDimensions(axis:0))
eval(nl,pl,rl,ds);let (ced,dt,rope)=wrap.prepare(refLat:rl,dinoHidden:ds,posmap:pm,H:64,nGen:6);let dz=zeros(dt.shape)
let src=enc(keys.map{k in present.contains(k) ? prepRGB(root.appendingPathComponent(k+"-fuente.png").path,512) : ones([512,512,3])})
let gateBytes=try Data(contentsOf:root.appendingPathComponent("gate.u8"));precondition(gateBytes.count==6*64*64);let gate=MLXArray(Array(gateBytes)).asType(.float32).reshaped([6,64,64,1])
func F(_ x:MLXArray)->MLXArray {concatenated([1,2].flatMap{ax in [-1,1].map{shift in x-roll(x,shift:shift,axis:ax)}},axis:3)}
let coeff=try Dictionary(uniqueKeysWithValues:[499,199].map{t in let b=try Data(contentsOf:root.deletingLastPathComponent().appendingPathComponent("corrector-\(t).f32"));precondition(b.count==32*4*4);return (t,MLXArray(b.withUnsafeBytes{Array($0.bindMemory(to:Float.self))},[32,4]))})
let traceURL=["native-start.json","inicio-recalculado.json"].map{cap.appendingPathComponent($0)}.first{FileManager.default.fileExists(atPath:$0.path)}!
let trace=try JSONSerialization.jsonObject(with:Data(contentsOf:traceURL)) as! [String:Any]
let (ss,ts)=uniPCSchedule(10);MLXRandom.seed(UInt64(trace["seed"] as! String)!);var lat=MLXRandom.normal([1,2,6,64,64,4]);eval(lat);precondition(sig(lat)==trace["noiseSHA256"] as! String)
let sched=UniPCScheduler(sigmas:ss,timesteps:ts)
for (i,t) in ts.enumerated(){
 let tt=MLXArray(Array(repeating:Float(t),count:12)),vc=wrap.predict(lat,tt,normalLat:nl,positionLat:pl,ced:ced,dino:dt,rope:rope,mvaScale:1,refScale:1),vu=wrap.predict(lat,tt,normalLat:nl,positionLat:pl,ced:nil,dino:dz,rope:rope,mvaScale:1,refScale:0);var v=vu+3*(vc-vu)
 if let c=coeff[t]{let alpha=1/sqrt(1+ss[i]*ss[i]),beta=ss[i]*alpha,x0=alpha*lat[0,0]-beta*v[0,0],delta=matmul(concatenated([F(x0),F(src)],axis:3),c)*gate
 let spatial=v[0,0]+delta;v=stacked([spatial,v[0,1]]).expandedDimensions(axis:0);print("delta max",abs(delta).max().item(Float.self))}
 lat=sched.step(v,t,lat);eval(lat);MLX.Memory.clearCache();print("H18",t);fflush(stdout)
}
for c in 0..<2{let img=clip((vae.decode(lat[0,c]/sf)+1)/2,min:0,max:1),data=pngData(concatenated((0..<6).map{img[$0]},axis:1))!,tag=c==0 ? "color":"mr"
 try data.write(to:root.appendingPathComponent("espacial-"+tag+".png"),options:.withoutOverwriting)}
