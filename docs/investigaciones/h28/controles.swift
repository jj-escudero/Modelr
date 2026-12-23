import Foundation
import MLX
@testable import HunyuanPaintMLX
let a=CommandLine.arguments,o=URL(fileURLWithPath:a[1]),md=try JSONSerialization.jsonObject(with:Data(contentsOf:o.appendingPathComponent("procedencia.json"))) as! [String:Any],j=URL(fileURLWithPath:md["j"] as! String),cap=URL(fileURLWithPath:md["cap"] as! String)
let d=try Data(contentsOf:j.appendingPathComponent("mesh.tmesh")),iv=d.withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))},nv=Int(iv[0]),nf=Int(iv[1]);precondition(d.count==8+32*nv+12*nf)
let mesh=MeshRender();mesh.loadMesh(iv[2..<(2+3*nv)].map{Float(bitPattern:$0)},Array(iv.suffix(nf*3)))
let win=try JSONDecoder().decode([String:[Int]].self,from:Data(contentsOf:o.appendingPathComponent("ventanas.json")))
let keys=["front","left","back","right","top","bottom"], el:[Float]=[0,0,0,0,90,-90],az:[Float]=[0,90,180,270,0,180]
for (i,v) in keys.enumerated(){let (n,p)=mesh.renderControl(el[i],az[i],1024),t=win[v]!,y=t[0],x=t[1];var l=[("-n",n),("-p",p)]
if v != "front" && (md["refs"] as! [String]).contains(v){l.append(("-aux",prepRGB(cap.appendingPathComponent(v+".png").path,1024)))}
for (s,im) in l{let r=im[y..<(y+512),x..<(x+512),0...];try r.asArray(Float.self).withUnsafeBytes{try Data($0).write(to:o.appendingPathComponent(v+s+".f32"),options:.withoutOverwriting)}}}
