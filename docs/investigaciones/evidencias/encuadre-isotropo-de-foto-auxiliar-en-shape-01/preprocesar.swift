import Foundation
import MLX
import CryptoKit
@testable import HunyuanPaintMLX
let a=CommandLine.arguments,o=URL(fileURLWithPath:a[1]),h=URL(fileURLWithPath:a[2])
for name in ["orco","traje","robot"]{
 let d=o.appendingPathComponent(name),md=try JSONSerialization.jsonObject(with:Data(contentsOf:h.appendingPathComponent(name+"/procedencia.json"))) as! [String:Any],cap=URL(fileURLWithPath:md["cap"] as! String)
 let terms=try JSONSerialization.jsonObject(with:Data(contentsOf:d.appendingPathComponent("transformadas.json"))) as! [String:[Int]];var hashes=[String:String]()
 for (k,v) in terms{let f=cap.appendingPathComponent(k+".png").path,w=v[0],x=v[1],y=v[2],im=prepRGB(f,w).asArray(Float.self),x0=max(0,x),x1=min(512,x+w),y0=max(0,y),y1=min(512,y+w);var dst=[Float](repeating:1,count:512*512*3)
  for yy in y0..<y1{let so=((yy-y)*w+x0-x)*3,to=(yy*512+x0)*3,n=(x1-x0)*3;dst.replaceSubrange(to..<(to+n),with:im[so..<(so+n)])}
  let fitted=dst.withUnsafeBytes{Data($0)},native=prepRGB(f,512).asArray(Float.self).withUnsafeBytes{Data($0)}
  if v==[512,0,0]{precondition(fitted==native)}
  for (tag,bytes) in [("situada",fitted),("original",native)]{let fn=k+"-"+tag+".f32";try bytes.write(to:d.appendingPathComponent(fn),options:.withoutOverwriting);hashes[fn]=SHA256.hash(data:bytes).map{String(format:"%02x",$0)}.joined()}
 }
 try JSONSerialization.data(withJSONObject:hashes,options:[.sortedKeys,.prettyPrinted]).write(to:d.appendingPathComponent("fuentes.json"))
}
