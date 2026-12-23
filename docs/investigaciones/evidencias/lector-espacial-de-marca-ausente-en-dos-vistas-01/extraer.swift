import Foundation
import MLX
@testable import HunyuanPaintMLX
let a=CommandLine.arguments,o=URL(fileURLWithPath:a[1]),weights=a[2]
let vae=PaintVAE(W(try Weights.loadTorch("\(weights)/hunyuan3d-paint-v2-0/vae/diffusion_pytorch_model.safetensors",renames:[(".to_out.0.",".to_out.")])))
let (w,wd)=Weights.splitPBR(try Weights.loadTorch("\(weights)/hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.safetensors"));let dual=PaintUNet(wd,pbr:true),ref=broadcast(w.a("learned_text_clip_ref").expandedDimensions(axis:0),to:[1,77,1024])
let keys=["front","left","back","right","top","bottom"], el:[Float]=[0,0,0,0,90,-90],az:[Float]=[0,90,180,270,0,180]
var prev="",mesh=MeshRender()
for line in try String(contentsOf:o.appendingPathComponent("lista.tsv"),encoding:.utf8).split(separator:"\n"){
 let t=line.components(separatedBy:"\t"),d=o.appendingPathComponent(t[0]),k=t[1],idx=keys.firstIndex(of:k)!,target=d.appendingPathComponent(k+"-bloque.f32")
 if FileManager.default.fileExists(atPath:target.path){continue}
 if prev != t[3]{let data=try Data(contentsOf:URL(fileURLWithPath:t[3])),iv=data.withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))},nv=Int(iv[0]),nf=Int(iv[1]);precondition(data.count==8+32*nv+12*nf);mesh=MeshRender();mesh.loadMesh(iv[2..<(2+3*nv)].map{Float(bitPattern:$0)},Array(iv.suffix(nf*3)));prev=t[3]}
 let b=mesh.projectedBounds(el[idx],az[idx],512)!,sil=mesh.silhouette(el[idx],az[idx],size:256)
 try JSONEncoder().encode([b.minX,b.maxX,b.minY,b.maxY]).write(to:d.appendingPathComponent(k+"-limites.json"));try Data(sil).write(to:d.appendingPathComponent(k+"-silueta.u8"))
 let im=prepRGB(t[2],512);try pngData(im)!.write(to:d.appendingPathComponent(k+"-sensor.png"))
 let token:MLXArray
 if t[4] != "-"{token=try loadArrays(url:URL(fileURLWithPath:t[4]))["down_0_0_0"]!}else{let z=vae.encodeMean(stacked([im])*2-1)*Float(0.18215);let xa=XAttn(mode:"w",numInBatch:1,nPbr:1);_=dual(z,zeros([1]),ref,xattn:xa);token=xa.conditionEmbed["down_0_0_0"]!}
 precondition(token.shape==[1,4096,320]);try token.asArray(Float.self).withUnsafeBytes{try Data($0).write(to:target,options:.withoutOverwriting)};print(t[0],k,t[4]=="-" ? "extraido":"reutilizado");fflush(stdout);MLX.Memory.clearCache()
}
