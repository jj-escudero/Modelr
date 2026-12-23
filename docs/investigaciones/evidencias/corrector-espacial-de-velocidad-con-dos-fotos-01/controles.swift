import MLX
import MLXRandom
import Foundation
import CryptoKit
@testable import HunyuanPaintMLX
let a=CommandLine.arguments,root=URL(fileURLWithPath:a[1]),z=URL(fileURLWithPath:a[2]),keys=["front","left","back","right","top","bottom"]
func sha(_ d:Data)->String {SHA256.hash(data:d).map{String(format:"%02x",$0)}.joined()}
for (k,rel) in [("moto","moto-perfil-checkpoint-01/paint")] {
 let j=z.appendingPathComponent(rel),o=root.appendingPathComponent(k);try FileManager.default.createDirectory(at:o,withIntermediateDirectories:false)
 let data=try Data(contentsOf:j.appendingPathComponent("mesh.tmesh")),iv=data.withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))},nv=Int(iv[0]),nf=Int(iv[1]);precondition(data.count==8+32*nv+12*nf)
 let mesh=MeshRender();mesh.loadMesh(iv[2..<(2+3*nv)].map{Float(bitPattern:$0)},Array(iv.suffix(nf*3)))
 func obj(_ name:String)throws->[String:Any]{try JSONSerialization.jsonObject(with:Data(contentsOf:j.appendingPathComponent(name))) as! [String:Any]}
 let req=try obj("request.json"),run=try obj("run.json"),refs=req["references"] as! [String:String],hashes=run["guideSHA256"] as! [String:String],seed=UInt64(req["seed"] as! String)!
 precondition(req["denseMesh"]==nil && req["projectReferences"] as? Bool != true)
 var files=[String:String]()
 let sequence=zip([Float(0),0,0,0,90,-90],[Float(0),90,180,270,0,180])
 for (i,pair) in sequence.enumerated(){let key=keys[i],(n,p)=mesh.renderControl(pair.0,pair.1,512)
 for (end,img) in [("-n.f32",n),("-p.f32",p)] {let d=img.asArray(Float.self).withUnsafeBytes{Data($0)},name=key+end;files[name]=sha(d)
 if k=="traje" {let old=try Data(contentsOf:j.appendingPathComponent("initial-conditioning/"+name));precondition(old==d,"No equivalence "+name)} else {try d.write(to:o.appendingPathComponent(name),options:.withoutOverwriting)}
 }
 if let ph=refs[key]{let f=URL(fileURLWithPath:ph),h=sha(try Data(contentsOf:f));precondition(h==hashes[key]);files[key+".png"]=h;if k != "traje" {try FileManager.default.createSymbolicLink(at:o.appendingPathComponent(key+".png"),withDestinationURL:f)}}
 }
 MLXRandom.seed(seed);let noise=MLXRandom.normal([1,2,6,64,64,4]);let h=noise.asArray(Float.self).withUnsafeBytes{sha(Data($0))}
 let receipt:[String:Any]=["files":files,"seed":String(seed),"views":keys,"noiseSHA256":h,"schema":1,"provenance":"Recomputed from archived native target; not a new inference","archivedJob":j.path,"meshSHA":sha(data)]
 if k=="traje" {let old=try obj("initial-conditioning/native-start.json");precondition(old["noiseSHA256"] as! String==h && old["files"] as! [String:String]==files)}
 try JSONSerialization.data(withJSONObject:receipt,options:[.prettyPrinted,.sortedKeys]).write(to:o.appendingPathComponent("inicio-recalculado.json"),options:.withoutOverwriting);print("geometria",k);fflush(stdout)
}
