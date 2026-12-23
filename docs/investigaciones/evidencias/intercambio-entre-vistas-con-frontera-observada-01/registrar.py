from pathlib import Path
import numpy as np,os,json
from PIL import Image
from scipy.ndimage import distance_transform_edt as edt
z=Path(os.environ['Z']);o=Path(os.environ['M8'])/'robot';cam=z/'robot-revisor-semantico-01/paint/iterative-decoder-review/round-01/decoder-cameras-512';cap=Path(os.environ['T'])/'robot'
keys='front left back right top bottom'.split();trace=json.loads((cap/'inicio-recalculado.json').read_text());reg=json.loads((cam/'registration.json').read_text());assert all(trace['files'][v+'.png']==reg['guideSHA256'][v] for v in keys[:4])
doc={}
for g in [32,64]:
 L=6*g*g;step=512//g;C=np.zeros((L,3),'f');valid=np.zeros(L,bool);edge=valid.copy()
 for i,v in enumerate(keys[:4]):
  rgb=np.asarray(Image.open(cam/(v+'-ref.png')).convert('RGB')).astype('f');alpha=np.array(Image.open(cam/(v+'-mask.png')).convert('L'))>=245;xyz=np.fromfile(cap/(v+'-p.f32'),'<f4').reshape(512,512,3);hit=(xyz<.99999).any(2)
  n=np.fromfile(cap/(v+'-n.f32'),'<f4').reshape(512,512,3)*2-1;n/=np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-8)
  y,x=np.mgrid[:g,:g]*step+step//2;q=(rgb+3)/(rgb+3).sum(2,keepdims=True)
  c=q[y,x];ok0=(edt(alpha&hit)[y,x]>step*.4);p=xyz[y,x];nn=n[y,x];st=[]
  for yy in [-step//4,0,step//4]:
   for xx in [-step//4,0,step//4]:st.append(np.linalg.norm(c-q[y+yy,x+xx],axis=2)<.065)
  safe=ok0&(np.mean(st,axis=0)>=.77);near=np.zeros((g,g),bool)
  for dy,dx in [(-1,0),(1,0),(0,1),(0,-1),(-1,-1),(-1,1),(1,-1),(1,1)]:
   roll=lambda a:np.roll(a,(dy,dx),(0,1));other=roll(safe);take=other&(np.linalg.norm(roll(c)-c,axis=2)>.12)&(np.sum(roll(nn)*nn,axis=2)>.65)&(np.linalg.norm(roll(p)-p,axis=2)<3*step/512)
   if dy:take[0 if dy>0 else -1,:]=False
   if dx:take[:,0 if dx>0 else -1]=False
   near|=take
  sl=slice(i*g*g,(i+1)*g*g);C[sl]=c.reshape(-1,3);valid[sl]=safe.ravel();edge[sl]=(safe&near).ravel()
 rows=np.flatnonzero(edge).astype('<i4');assert len(rows)>0;vv=np.arange(L)//(g*g);tot=0
 with (o/f'{g}-conflicto.u8').open('wb') as f:
  for a in range(0,len(rows),48):
   r=rows[a:a+48];pen=(valid[None,:]&(vv[None,:]!=vv[r,None])&(np.linalg.norm(C[None,:,:]-C[r,None,:],axis=2)>.12)).astype('B')
   tot+=int(pen.sum());pen.tofile(f)
 rows.tofile(o/f'{g}-rows.i32');doc[g]=dict(rows=len(rows),eligibleKeys=int(valid.sum()),penalized=tot,byView=np.bincount(vv[rows],minlength=6).tolist())
(o/'soporte.json').write_text(json.dumps(doc,indent=2));print(doc)
