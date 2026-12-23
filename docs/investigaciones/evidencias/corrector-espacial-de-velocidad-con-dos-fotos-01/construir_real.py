from pathlib import Path
import os
m=Path(os.environ['M18']);s=(Path(os.environ['M13'])/'ensayo.swift').read_text();s=s[:s.index('let front=')]+'''let md=try JSONSerialization.jsonObject(with:Data(contentsOf:root.appendingPathComponent("procedencia.json"))) as! [String:Any],present=Set(md["refs"] as! [String])
let front=cap.appendingPathComponent("front.png").path,paths=Dictionary(uniqueKeysWithValues:keys.dropFirst().filter{present.contains($0)}.map{($0,cap.appendingPathComponent($0+".png").path)})
'''+s[s.index('let rl='):s.index('let delta=')]+'''let src=enc(keys.map{k in present.contains(k) ? prepRGB(root.appendingPathComponent(k+"-fuente.png").path,512) : ones([512,512,3])})
let gateBytes=try Data(contentsOf:root.appendingPathComponent("gate.u8"));precondition(gateBytes.count==6*64*64);let gate=MLXArray(Array(gateBytes)).asType(.float32).reshaped([6,64,64,1])
func F(_ x:MLXArray)->MLXArray {concatenated([1,2].flatMap{ax in [-1,1].map{shift in x-roll(x,shift:shift,axis:ax)}},axis:3)}
let coeff=try Dictionary(uniqueKeysWithValues:[499,199].map{t in let b=try Data(contentsOf:root.deletingLastPathComponent().appendingPathComponent("corrector-\\(t).f32"));precondition(b.count==32*4*4);return (t,MLXArray(b.withUnsafeBytes{Array($0.bindMemory(to:Float.self))},[32,4]))})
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
'''+s[s.index('for c in 0..<2'):].replace('adaptador-', 'espacial-')
(m/'real.swift').write_text(s)
q=(Path(os.environ['M9'])/'qa_orco.py').read_text().replace("os.environ['M9']","os.environ['M18']").replace("'codigo'","'espacial'").replace("'H9'","'H18'");(m/'qa_orco.py').write_text(q)
