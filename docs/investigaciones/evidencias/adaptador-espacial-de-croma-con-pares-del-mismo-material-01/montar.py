from pathlib import Path
import os,json,hashlib
m,j,q,z=(Path(os.environ[k]) for k in ('M13','J','Q','Z'));s=(j/'pulso.swift').read_text();p=s.index('let hint=');end=s.index('let (ss,ts)',p)
s=s[:p]+'''let delta=stacked(try keys.map{key in let b=try Data(contentsOf:root.appendingPathComponent(key+"-pred.f32"));precondition(b.count==64*64*4*4);return MLXArray(b.withUnsafeBytes{Array($0.bindMemory(to:Float.self))},[64,64,4])});eval(delta)
'''+s[end:];beg=s.index('var prefix=');s=s[:beg]+'''var lat=initLat;let sched=UniPCScheduler(sigmas:ss,timesteps:ts)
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
''';(m/'ensayo.swift').write_text(s)
for f in ['qa.py','anchura.py','axiales.py','cotejo_dos_fotos.py','localizar_veto.py']:
 y=(q/f).read_text().replace("os.environ['Q']","os.environ['M13']").replace("'espacial'","'adaptador'").replace('espacial 1:1','adaptador').replace("'H5'","'H13'").replace('correctas_ambas_h5','correctas_ambas_h13')
 if f=='localizar_veto.py':y=y.replace(' i,(count,m,ar)=max',' if not gr:\n  summary[name]=out;continue\n i,(count,m,ar)=max')
 (m/f).write_text(y)
for f in ['emisores-y-receptores-qa.npz','inscripcion-qa.json']:(m/'traje'/f).symlink_to(q/'traje'/f)
for tag in ['color','mr']:
 f=j/'traje'/('control-'+tag+'.png');b=(z/'traje-seis-desde-shape-factorial-01/g6-s1714655987/paint'/('decoder-'+tag+'.png'));assert hashlib.sha256(f.read_bytes()).digest()==hashlib.sha256(b.read_bytes()).digest();(m/'traje'/f.name).symlink_to(f)
