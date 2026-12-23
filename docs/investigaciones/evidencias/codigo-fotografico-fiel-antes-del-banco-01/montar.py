from pathlib import Path
import os,json,hashlib,sys
m,t,u,e=(Path(os.environ[k]) for k in ('M9','T','U','E'));root=m/'orco';cap=t/'orco';z=e.parent
sys.path.insert(0,str(e));from preparar import prot
pr=prot();assert pr==json.loads((e/'protegidos-antes.json').read_text());(m/'protegidos-antes.json').write_text(json.dumps(pr,indent=2))
trace=json.loads((cap/'inicio-recalculado.json').read_text());job=Path(trace['archivedJob'])
hashf=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for k,v in trace['files'].items():assert hashf(cap/k)==v,k
for tag in ['color','mr']:
 f=u/'orco'/('control-'+tag+'.png');assert hashf(f)==hashf(job/('decoder-'+tag+'.png'));(root/f.name).symlink_to(f)
s=(u/'ensayo.swift').read_text().split('var prefix=')[0];a=s.index('let rl=');b=s.index('let trace=',a)
s=s[:a]+'''var lats=[enc([prepRGB(front,512)])]
for key in keys.dropFirst() where paths[key] != nil {
 let rawZ=try Data(contentsOf:root.appendingPathComponent(key+"-z.f32"));precondition(rawZ.count==64*64*4*4)
 let fit=MLXArray(rawZ.withUnsafeBytes{Array($0.bindMemory(to:Float.self))},[1,64,64,4])*sf
 lats.append(fit)
}
let rl=concatenated(lats,axis:0).expandedDimensions(axis:0),ds=dino(imagenetNorm(prepRGB(front,518)).expandedDimensions(axis:0))
eval(nl,pl,rl,ds);let (ced,dt,rope)=wrap.prepare(refLat:rl,dinoHidden:ds,posmap:pm,H:64,nGen:6);let dz=zeros(dt.shape)
'''+s[b:]+'''
var lat=start;let sched=UniPCScheduler(sigmas:ss,timesteps:ts)
for t in ts {let tt=MLXArray(Array(repeating:Float(t),count:12))
 let vc=wrap.predict(lat,tt,normalLat:nl,positionLat:pl,ced:ced,dino:dt,rope:rope,mvaScale:1,refScale:1)
 let vu=wrap.predict(lat,tt,normalLat:nl,positionLat:pl,ced:nil,dino:dz,rope:rope,mvaScale:1,refScale:0)
 lat=sched.step(vu+3*(vc-vu),t,lat);eval(lat);MLX.Memory.clearCache();print("codigo",t);fflush(stdout)
}
for c in 0..<2 {let img=clip((vae.decode(lat[0,c]/sf)+1)/2,min:0,max:1),tag=c==0 ? "color":"mr",data=pngData(concatenated((0..<6).map{img[$0]},axis:1))!;try data.write(to:root.appendingPathComponent("codigo-"+tag+".png"),options:.withoutOverwriting)}
'''
(m/'ensayo.swift').write_text(s)
s=(u/'qa_orco.py').read_text().replace("os.environ['U']","os.environ['M9']").replace("'frontera'","'codigo'").replace("'H6'","'H9'").replace("inputmask=np.fromfile(d/'indicio-t399'/(v+'-mask.u8'),'B').reshape(512,512)>0;areas={'interior':safe}","areas={'interior':safe}").replace(" if inputmask.any():areas.update(indicio=safe&inputmask,lejos=safe&(edt(~inputmask)>9))",''' for kk,box,name in locations:
  if v!=kk:continue
  x,y,xx,yy=box;mask=np.zeros_like(safe);mask[y:yy,x:xx]=True;areas[name]=safe&mask''').replace('perfil reservado al ajuste','cinturon perfil der.')
(m/'qa_orco.py').write_text(s)
