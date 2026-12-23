from pathlib import Path
import numpy as np,os,json,hashlib
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt as edt
z,o=(Path(os.environ[k]) for k in ('Z','M11'));d=o/'traje';base=z/'traje-seis-desde-shape-factorial-01';j=base/'g4-s1714655987/paint';cap=j/'initial-conditioning';rec=json.loads((cap/'native-start.json').read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
keys='front left back right'.split();assert all(not (cap/(k+'.png')).exists() for k in ['top','bottom']);assert set(json.loads((j/'request.json').read_text())['references'])==set(keys)
for f,h in rec['files'].items():assert sha(cap/f)==h
def bounds(m):
 y,x=np.where(m);return np.array([y.min(),x.min()]),np.array([np.ptp(y),np.ptp(x)])
def raw(k,s):return np.fromfile(cap/(k+'-'+s+'.f32'),'<f4').reshape(512,512,3)
views=[]
for k in keys:
 p=raw(k,'p');hit=(p<.99999).any(2);n=raw(k,'n')*2-1;n/=np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-8)
 ph=np.array(Image.open(cap/(k+'.png')).convert('RGBA').resize((512,512),Image.Resampling.BICUBIC));a=ph[:,:,3]>=245
 lo,hw=bounds(hit);al,aw=bounds(a);ij=np.indices((512,512)).transpose(1,2,0);xy=np.rint((ij-lo)*aw/hw+al).astype('i').clip(0,511);y,x=xy.transpose(2,0,1)
 clr=ph[:,:,:3].astype('f')+3;clr/=clr.sum(2,keepdims=True);c=clr[y,x];ok=(edt(hit)>4)&(edt(a)[y,x]>4)
 # Require local colour to be repeatable over the receiving neighbourhood, not a QA pigment label.
 for dy,dx in [(-2,0),(2,0),(0,-2),(0,2)]:ok&=(np.linalg.norm(c-np.roll(c,(dy,dx),(0,1)),axis=2)<.065)
 px=np.flatnonzero(ok);views.append((p.reshape(-1,3),n.reshape(-1,3),c.reshape(-1,3),ok.ravel(),px,cKDTree(p.reshape(-1,3)[px])))
meta={}
for g in (32,64):
 rows=[];ww=[];step=512//g;cy,cx=np.mgrid[:g,:g]*step+step//2;ind=(cy*512+cx).ravel()
 for i in [1,2,3]:
  p,n,c,ok,_,_=views[i];ii=np.flatnonzero(ok[ind]);ids=ind[ii];w=np.zeros((len(ii),4),'f');w[:,i]=1
  for v,(pp,nn,cc,_,px,tree) in enumerate(views):
   if v==i:continue
   dist,k=tree.query(p[ids]);tap=px[k]
   w[:,v]=(dist<.003)&(np.sum(n[ids]*nn[tap],axis=1)>.94)&(np.linalg.norm(c[ids]-cc[tap],axis=1)<.065)
  keep=w.sum(1)>=2;ww.extend(w[keep]/w[keep].sum(1,keepdims=True));rows.extend(i*g*g+ii[keep])
 rr=np.array(rows,'<i4');wt=np.array(ww,'<f4');assert len(rr)>0
 rr.tofile(d/f'{g}-rows.i32');wt.tofile(d/f'{g}-pesos.f32');meta[g]=dict(filas=len(rr),porVista=np.bincount(rr//(g*g),minlength=6).tolist(),nFotos=np.bincount((wt>0).sum(1),minlength=5).tolist())
(d/'soporte.json').write_text(json.dumps(meta,indent=2));print(meta)
for tag in ['color','mr']:(d/('control-'+tag+'.png')).symlink_to(j/('decoder-'+tag+'.png'))
