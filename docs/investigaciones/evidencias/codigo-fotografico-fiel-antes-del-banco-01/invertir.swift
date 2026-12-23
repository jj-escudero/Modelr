import Foundation
import MLX
@testable import HunyuanPaintMLX
let a=CommandLine.arguments,o=URL(fileURLWithPath:a[1]),cap=URL(fileURLWithPath:a[2]),w=a[3]
let vae=PaintVAE(W(try Weights.loadTorch(w,renames:[(".to_out.0.",".to_out.")])))
func save(_ x:MLXArray,_ s:String)throws{try pngData(clip(x[0],min:0,max:1))!.write(to:o.appendingPathComponent(s+".png"),options:.withoutOverwriting)}
for key in ["left","back","right"]{
 let x=prepRGB(cap.appendingPathComponent(key+".png").path,512).expandedDimensions(axis:0)
 let z0=vae.encodeMean(x*2-1);eval(x,z0)
 let mask=MLXArray(Array(try Data(contentsOf:o.appendingPathComponent(key+"-alfa.u8")))).reshaped([1,512,512,1]).asType(.float32)
 let lm=(sum(mask.reshaped([1,64,8,64,8,1]),axes:[2,4]) .> 0).asType(.float32)
 let target=x,wt=mask+Float(0.1)
 func rgb(_ z:MLXArray)->MLXArray{(vae.decode(z)+1)/2}
 let cost:(MLXArray)->MLXArray={z in let e=rgb(z)-target;return mean((sqrt(e*e+Float(0.00006))-Float(0.007746))*wt)}
 var z=z0,mm=zeros(z0.shape),vv=zeros(z0.shape)
 try save(x,key+"-foto");try save(rgb(z0),key+"-base")
 for i in 1...8{
 let g=grad(cost)(z).asType(.float32)*lm;mm=Float(0.9)*mm+Float(0.1)*g;vv=Float(0.999)*vv+Float(0.001)*g*g
 let mh=mm/(1-pow(Float(0.9),Float(i))),vh=vv/(1-pow(Float(0.999),Float(i)))
 z=z0+clip(z-z0-Float(0.06)*mh/(sqrt(vh)+Float(1e-8)),min:-0.45,max:0.45)*lm
 eval(z,mm,vv);MLX.Memory.clearCache()
 }
 try save(rgb(z),key+"-ajuste");try z.asArray(Float.self).withUnsafeBytes{try Data($0).write(to:o.appendingPathComponent(key+"-z.f32"),options:.withoutOverwriting)}
 print(key,"rms",sqrt(mean((z-z0)*(z-z0))).item(Float.self));fflush(stdout)
}
