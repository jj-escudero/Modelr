from pathlib import Path
import os,json
o,h=(Path(os.environ[k]) for k in ('M20','M18'))
result=json.loads((o/'decision.json').read_text());assert result['pasa']
for k in ('orco',):
 d=o/k;d.mkdir(exist_ok=True)
 for f in ['gate.u8','procedencia.json','control-color.png','control-mr.png','bordes-qa.npz']+[p.name for p in (h/k).glob('*-fuente.png')]:
  (d/f).symlink_to(h/k/f)
s=(h/'real.swift').read_text();i=s.index('func F(');j=s.index('let traceURL',i);s=s[:i]+'''let detail=src-(roll(src,shift:-1,axis:1)+roll(src,shift:1,axis:1)+roll(src,shift:-1,axis:2)+roll(src,shift:1,axis:2))/4
let q=Float(0.25)*detail/maximum(sqrt(sum(detail*detail,axis:3,keepDims:true)),1)*gate,dx=stacked([q,zeros(q.shape)]).expandedDimensions(axis:0)
let gain:[Int:Float]=[499:%s,199:%s]
'''%(result['tortuga']['499']['ganancia'],result['tortuga']['199']['ganancia'])+s[j:];i=s.index(' if let c=');j=s.index(' lat=sched.step',i)
s=s[:i]+''' if let g=gain[t]{let plus=wrap.predict(lat+dx,tt,normalLat:nl,positionLat:pl,ced:ced,dino:dt,rope:rope,mvaScale:1,refScale:1);eval(plus)
 let minus=wrap.predict(lat-dx,tt,normalLat:nl,positionLat:pl,ced:ced,dino:dt,rope:rope,mvaScale:1,refScale:1)
 v=stacked([v[0,0]+(plus[0,0]-minus[0,0])*(Float(1.5)*g),v[0,1]]).expandedDimensions(axis:0)
 }
'''+s[j:];(o/'real.swift').write_text(s.replace('"H18"','"H20"'))
for p in ['qa_orco.py','ampliacion_orco.py','cotejo_bordes.py']:(o/p).write_text((h/p).read_text().replace("os.environ['M18']","os.environ['M20']").replace("'H18'","'H20'"))
