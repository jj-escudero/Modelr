from pathlib import Path
import numpy as np,os,json
o,h=(Path(os.environ[k]) for k in ('M20','M18'))
def spatial(z,g):
 a=z-sum(np.roll(z,s,axis=ax) for ax in (1,2) for s in (-1,1))/4
 a*=np.minimum(1,1/np.maximum(np.linalg.norm(a,axis=3,keepdims=True),1e-8));return (.25*a*g[...,None]).astype('<f4')
for k in ('centauro','moto','tortuga'):
 d=o/k;d.mkdir(exist_ok=True);p=h/k;gate=np.fromfile(p/'gate.u8','B').reshape(6,64,64)>0;z=np.fromfile(p/'src.f32','<f4').reshape(6,64,64,4);a=spatial(z,gate);a.tofile(d/'situada.f32')
 b=a.copy()
 for v in range(6):
  sel=gate[v];pts=a[v][sel];b[v][sel]=np.roll(pts,len(pts)//2,axis=0)
 b.tofile(d/'descolocada.f32')
s=(h/'profesor.swift').read_text();i=s.index(' let src=');j=s.index(' MLXRandom.seed',i);s=s[:i]+''' let out=URL(fileURLWithPath:a[3]).appendingPathComponent(name)
'''+s[j:];i=s.index(' let vc=');s=s[:i]+''' for arm in (name=="tortuga" ? ["situada","descolocada"] : ["situada"]){
  let dat=try Data(contentsOf:out.appendingPathComponent(arm+".f32")),q=MLXArray(dat.withUnsafeBytes{Array($0.bindMemory(to:Float.self))},[6,64,64,4]);let dx=stacked([q,zeros(q.shape)]).expandedDimensions(axis:0)
  let plus=wrap.predict(s+dx,tt,normalLat:nl,positionLat:pl,ced:ced,dino:dt,rope:rope,mvaScale:1,refScale:1);eval(plus)
  let minus=wrap.predict(s-dx,tt,normalLat:nl,positionLat:pl,ced:ced,dino:dt,rope:rope,mvaScale:1,refScale:1);let dv=(plus-minus)*Float(1.5)
  try dump(dv[0,0],out.appendingPathComponent(arm+"-\\(t).f32"));print(name,t,arm);fflush(stdout);MLX.Memory.clearCache()
 }
 }
}
''';(o/'respuesta.swift').write_text(s)
