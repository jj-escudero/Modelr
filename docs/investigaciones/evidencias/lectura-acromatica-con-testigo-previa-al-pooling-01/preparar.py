from pathlib import Path
import numpy as np,os,json
h,m=(Path(os.environ[k]) for k in ('M11','M15'));d=m/'traje';ctx={};exec((h/'pesos.py').read_text().split('meta={}')[0],ctx);views=ctx['views'];cap=ctx['cap'];keys=ctx['keys'];meta={}
for g in [32,64]:
 for f in [f'{g}-rows.i32',f'{g}-pesos.f32']:(d/f).symlink_to(h/'traje'/f)
 rows=np.fromfile(d/f'{g}-rows.i32','<i4');weights=np.fromfile(d/f'{g}-pesos.f32','<f4').reshape(-1,4);take=[]
 for i,r in enumerate(rows):
  v=r//(g*g);y,x=divmod(r%(g*g),g);u=(y*512//g+256//g)*512+(x*512//g+256//g);other=next(int(k) for k in np.flatnonzero(weights[i]) if k!=v);p,n,c,ok,px,tree=views[other];dist,k=tree.query(views[v][0][u]);assert dist<.003
  take.append(max(np.linalg.norm(views[v][2][u]-1/3),np.linalg.norm(c[px[k]]-1/3))<=.044)
 take=np.asarray(take);take.astype('B').tofile(d/f'{g}-neutro.u8');meta[g]=dict(active=int(take.sum()),total=len(take))
(d/'soporte.json').write_text(json.dumps(meta,indent=2));print(meta)
for f in ['control-color.png','control-mr.png','emisores-y-receptores-qa.npz','inscripcion-qa.json']:(d/f).symlink_to(h/'traje'/f)
