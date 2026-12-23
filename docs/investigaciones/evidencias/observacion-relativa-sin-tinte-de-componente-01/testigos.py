from pathlib import Path
import numpy as np,os,json
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt as edt
from PIL import Image
h,m=map(Path,[os.environ['M18'],os.environ['M23']]);keys='front left back right top bottom'.split()
def lin(s):return np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
def run(k):
 d=Path(os.environ['M24'])/k;d.mkdir(exist_ok=True);md=json.loads((h/k/'procedencia.json').read_text());cap=Path(md['cap']);views={}
 def bounds(b):
  y,x=np.where(b);return np.array([y.min(),x.min()]),np.array([np.ptp(y),np.ptp(x)])
 for v in md['refs']:
  raw=np.array(Image.open(cap/(v+'.png')).convert('RGBA').resize((512,512),Image.Resampling.BICUBIC));a=raw[:,:,3]>245;pos=np.fromfile(cap/(v+'-p.f32'),'<f4').reshape(-1,3);nn=np.fromfile(cap/(v+'-n.f32'),'<f4').reshape(-1,3)*2-1;nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-8);g=(pos<.99999).any(1).reshape(512,512)
  lo,hw=bounds(g);al,aw=bounds(a);y,x=np.rint((np.indices((512,512)).transpose(1,2,0)-lo)*aw/hw+al).astype('i').clip(0,511).transpose(2,0,1)
  im=raw[y,x,:3].astype('f')/255;l=lin(im);den=l.sum(2);c=(l/np.maximum(den[:,:,None],.0001)).reshape(-1,3)
  valid=(edt(g)>4)&(edt(a)[y,x]>4)&(den>.035)&(im.max(2)<.985);ids=np.flatnonzero(valid)
  views[v]=(ids,cKDTree(pos[ids]),pos,nn,c)
 meta={}
 for v,(ii,tree,p,n,c) in views.items():
  bits=np.zeros(len(ii),np.uint8);total=c[ii].copy();lo=c[ii].copy();hi=lo.copy();counter=np.ones(len(ii),'i');conflict=np.zeros(len(ii),bool)
  for other,(jj,t,pp,nn,cc) in views.items():
   if other==v:continue
   ds,ix=t.query(p[ii]);target=jj[ix];dr,rev=tree.query(pp[target]);ok=(ds<.003)&(np.linalg.norm(p[ii]-p[ii[rev]],axis=1)<.002)&((n[ii]*nn[target]).sum(1)>.94)
   agree=np.linalg.norm(c[ii]-cc[target],axis=1)<=.065;conflict|=ok&~agree;accept=ok&agree;bits[accept]|=1<<keys.index(other);counter+=accept;total[accept]+=cc[target[accept]];lo[accept]=np.minimum(lo[accept],cc[target[accept]]);hi[accept]=np.maximum(hi[accept],cc[target[accept]])
  yes=(counter>=2)&~conflict;mask=np.zeros((512*512,),bool);mask[ii[yes]]=True
  # abstention near uncertain boundary: tapered confidence, not extrapolated to unseen neighbours.
  rad=np.linalg.norm(hi-lo,axis=1)/2+.025;obs=np.zeros((512*512,5),'f');obs[ii[yes],:3]=(total/counter[:,None])[yes];obs[ii[yes],3]=rad[yes];obs[:,4]=np.minimum(1,edt(mask.reshape(512,512)).ravel()/2)
  prior=m/k/(v+'-observacion.f32');assert obs.tobytes()==prior.read_bytes();labels=np.zeros(512*512,np.uint8);labels[ii[yes]]=bits[yes];labels.tofile(d/(v+'-testigos.u8'));meta[v]=dict(pixeles=int(yes.sum()),rechazados_por_conflicto=int(conflict.sum()))
 (d/'soporte.json').write_text(json.dumps(meta,indent=2));print(k,meta)
if __name__=='__main__':
 for k in ('orco','robot','traje'):run(k)
