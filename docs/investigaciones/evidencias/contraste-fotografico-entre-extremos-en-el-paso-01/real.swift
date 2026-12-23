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
let gateBytes=try Data(contentsOf:root.appendingPathComponent("gate.u8"));precondition(gateBytes.count==6*64*64);let gate=MLXArray(Array(gateBytes)).asType(.float32).reshaped([6,64,64,1])
func pares(_ k:String,_ ext:String)throws->(MLXArray,MLXArray){
 let dat=try Data(contentsOf:root.appendingPathComponent(k+"-"+ext+".i32"));let ii=dat.withUnsafeBytes{Array($0.bindMemory(to:Int32.self))};precondition(ii.count>0 && ii.count%2==0)
 return (MLXArray(stride(from:0,to:ii.count,by:2).map{ii[$0]}),MLXArray(stride(from:1,to:ii.count,by:2).map{ii[$0]}))
}
func dirigir(_ x:MLXArray,_ i:Int,_ t:Int)throws->MLXArray{
 let k=keys[i]
 if !FileManager.default.fileExists(atPath:root.appendingPathComponent(k+"-pares.i32").path){return x}
 let (aa,bb)=try pares(k,"pares"),(nn,mm)=try pares(k,"neutros")
 let dat=try Data(contentsOf:root.appendingPathComponent(k+"-sentido.f32"));let tar=MLXArray(dat.withUnsafeBytes{Array($0.bindMemory(to:Float.self))},[aa.dim(0),3])
 let mag=sqrt(sum(tar*tar,axis:1)+Float(1e-10)),unit=tar/mag.expandedDimensions(axis:1)
 func rgb(_ z:MLXArray)->MLXArray{clip((vae.decode(z.expandedDimensions(axis:0)/sf)+1)/2,min:0,max:1).reshaped([-1,3])}
 func chrom(_ v:MLXArray)->MLXArray{let u=v+Float(3.0/255);return u/sum(u,axis:1,keepDims:true)}
 let base=stopGradient(rgb(x));let nc=chrom(base);let oldN=take(nc,mm,axis:0)-take(nc,nn,axis:0);let floor=maximum(sqrt(sum(oldN*oldN,axis:1)+Float(1e-10)),Float(0.015))
 let anchor=concatenated([aa,bb,nn,mm],axis:0),old=take(base,anchor,axis:0)
 eval(old,floor,unit,mag)
 let loss:(MLXArray)->MLXArray={ z in
  let im=rgb(z),c=chrom(im),diff=take(c,bb,axis:0)-take(c,aa,axis:0),short=maximum(mag-sum(diff*unit,axis:1),0)
  let nd=take(c,mm,axis:0)-take(c,nn,axis:0),spill=maximum(sqrt(sum(nd*nd,axis:1)+Float(1e-10))-floor,0)
  let change=take(im,anchor,axis:0)-old
  return mean(short*short)+mean(spill*spill)+Float(0.25)*mean(change*change)
 }
 let lm=gate[i],g=grad(loss)(x).asType(.float32)*lm;let lens=sqrt(mean(g*g,axis:2,keepDims:true)+Float(1e-16))
 let direction=g/maximum(lens,mean(lens)/(mean(lm)+Float(1e-6)));eval(direction)
 let initial=loss(x).item(Float.self)
 for step:Float in [0.125,0.0625]{
  let next=x-step*direction,final=loss(next).item(Float.self)
  if final<initial{print("extremos",t,k,initial,final,step);return next}
 }
 print("abstencion",t,k,initial);return x
}
let traceURL=["native-start.json","inicio-recalculado.json"].map{cap.appendingPathComponent($0)}.first{FileManager.default.fileExists(atPath:$0.path)}!
let trace=try JSONSerialization.jsonObject(with:Data(contentsOf:traceURL)) as! [String:Any]
let (ss,ts)=uniPCSchedule(10);MLXRandom.seed(UInt64(trace["seed"] as! String)!);var lat=MLXRandom.normal([1,2,6,64,64,4]);eval(lat);precondition(sig(lat)==trace["noiseSHA256"] as! String)
let sched=UniPCScheduler(sigmas:ss,timesteps:ts)
for (i,t) in ts.enumerated(){
 let tt=MLXArray(Array(repeating:Float(t),count:12)),vc=wrap.predict(lat,tt,normalLat:nl,positionLat:pl,ced:ced,dino:dt,rope:rope,mvaScale:1,refScale:1),vu=wrap.predict(lat,tt,normalLat:nl,positionLat:pl,ced:nil,dino:dz,rope:rope,mvaScale:1,refScale:0);var v=vu+3*(vc-vu)
 if t==499 || t==199{
 let alpha=1/sqrt(1+ss[i]*ss[i]),beta=ss[i]*alpha,x0=alpha*lat[0,0]-beta*v[0,0];eval(x0,v);MLX.Memory.clearCache()
 var corr=[MLXArray]();for i in keys.indices{let zz=try dirigir(x0[i],i,t);eval(zz);corr.append((zz-x0[i])/beta);MLX.Memory.clearCache()}
 v=stacked([v[0,0]-stacked(corr),v[0,1]]).expandedDimensions(axis:0)
 }
 lat=sched.step(v,t,lat);eval(lat);MLX.Memory.clearCache();print("H19",t);fflush(stdout)
}
for c in 0..<2{let img=clip((vae.decode(lat[0,c]/sf)+1)/2,min:0,max:1),data=pngData(concatenated((0..<6).map{img[$0]},axis:1))!,tag=c==0 ? "color":"mr"
 try data.write(to:root.appendingPathComponent("espacial-"+tag+".png"),options:.withoutOverwriting)}
