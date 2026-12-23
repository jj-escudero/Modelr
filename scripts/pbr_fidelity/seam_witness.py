"""One-sided, artist-authorised seam repair. Same physical edge, local original-colour witnesses.
No nominal uncorrupted answer, named material or known corruption radius is read by the repair."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from material_vote import rgb,sample
from oblique import raster
from scipy import ndimage as nd
def repair(j,src,mrf,donor,config,dest,lock=None):
 cfg=json.loads(config.read_text());cam=raster(j/'mesh.tmesh',*cfg['camara']);words=np.fromfile(j/'mesh.tmesh','<u4');nv,nf=map(int,words[:2]);p=words[2:2+3*nv].view('f').reshape(-1,3)[:,[0,2,1]]*[-1,1,-1];p-=(p.min(0)+p.max(0))/2;p*=.575/np.linalg.norm(p,axis=1).max()
 uv=words[2+6*nv:2+8*nv].view('f').reshape(-1,2)*2047;faces=words[2+8*nv:].reshape(-1,3);ix=np.fromfile(j/'index.bin','i4');pos=np.fromfile(j/'pos.bin','f').reshape(-1,3)
 ids=np.full(2048**2,-1,'i');ids[ix]=np.arange(len(ix));xy=(cam[0][...,:2]*2047).round().astype(int);view=ids[xy[...,1]*2048+xy[...,0]];seed=[]
 for line in cfg['trazos_xy']:
  for a,b in zip(line,line[1:]):
   for x,y in np.linspace(a,b,1+int(np.linalg.norm(np.subtract(a,b))*2)).round().astype(int):
    if cam[1][y,x] and view[y,x]>=0:seed.append(view[y,x])
 if not seed:raise ValueError('Trazo sin superficie')
 tree=cKDTree(pos[np.unique(seed)]);R=cfg['radio_fraccion_diagonal']*np.linalg.norm(p.max(0)-p.min(0));_,vp=np.unique(np.round(p,6),axis=0,return_inverse=True);edges={}
 for tri in faces:
  for i in range(3):
   a,b,c=tri[[i,(i+1)%3,(i+2)%3]];a,b=(a,b) if vp[a]<vp[b] else (b,a);edges.setdefault((vp[a],vp[b]),[]).append((a,b,c))
 base=rgb(src);F=rgb(mrf);B=rgb(donor);new=base.copy().reshape(-1,3);importance=np.zeros(len(new),'f');records=[]
 protected=np.asarray(Image.open(lock),dtype=bool).ravel() if lock else np.zeros(len(new),bool)
 for ed in edges.values():
  if len(ed)!=2:continue
  (a,b,c),(e,f,g)=ed
  if np.linalg.norm(uv[a]-uv[e])<3:continue
  t=np.linspace(0,1,max(4,1+int(max(np.linalg.norm(uv[b]-uv[a]),np.linalg.norm(uv[e]-uv[f])))))
  pts=p[a]+t[:,None]*(p[b]-p[a]);d=tree.query(pts)[0];near=d<R
  if not near.any():continue
  def side(a,b,c):
   ab=uv[b]-uv[a];per=np.array([-ab[1],ab[0]])/max(np.linalg.norm(ab),1e-8);per*=np.sign(per@(uv[c]-uv[a]));q=uv[a]+t[:,None]*ab;h=(uv[c]-uv[a])@per;proj=(uv[c]-uv[a])@ab/max(ab@ab,.001)
   def calc(s):
    v=q+s*per;return sample(base,v[:,1],v[:,0])
   def inside(s):
    v=s/max(h,.001);u=t-v*proj;return (u>=0)&(u+v<=1)
   return q,per,calc,inside
  sides=[side(*tri) for tri in ed]
  for ii in [0,1]:
   q,per,calc,inside=sides[ii];q1,pe1,calc1,in1=sides[1-ii]
   left,right=calc(1.5),calc1(1.5);dist=lambda a,b:abs(a-b).mean(1)
   gap=dist(left,right);gt=right-left
   fetch=lambda im,q,off:sample(im,(q+off)[:,1],(q+off)[:,0])
   mf=abs(fetch(F,q,per*1.5)-fetch(F,q1,pe1*1.5))[:,1:].max(1)
   alt=dist(fetch(B,q,per*1.5),fetch(B,q1,pe1*1.5))
   away=calc1(4);valid=near&inside(1.5)&in1(4)&(dist(away,right)<10)&(gap>18)&(alt<.6*gap)&(mf<20)
   if not valid.any():continue
   for depth in [5,9,16,24]:
    anchor=calc(depth);anchor2=calc(depth+2)
    yes=valid&inside(depth+2)&(dist(anchor,anchor2)<9)&(dist(anchor,right)<np.minimum(14,.40*gap))
    yes&=(nd.convolve1d(yes.astype('i'),np.ones(3,'i'),mode='constant')>=2)
    if not yes.any():continue
    for s in np.arange(0,depth+.1,.65):
     xy=q+s*per;x,y=xy.round().astype(int).clip(0,2047).T;rr=y*2048+x;row=ids[rr];v=base[y,x]
     # Apply to genuine surface samples, only along a verified excursion in RGB.
     proj=((anchor-v)*gt).sum(1)/np.maximum((gt*gt).sum(1),1)
     orth=np.linalg.norm((anchor-v)-proj[:,None]*gt,axis=1)
     ok=yes&inside(s)&(~protected[rr])&(row>=0)&(np.linalg.norm(pos[row]-pts,axis=1)<R)&(proj>.08)&(proj<1.6)&(orth<14)
     proof=np.clip(1-dist(anchor,right)/(.4*gap).clip(1),0,1)*np.clip(1-d/R,0,1)
     win=ok&(proof>importance[rr]);importance[rr[win]]=proof[win];new[rr[win]]=v[win]+(proof[win]*proj[win])[:,None]*gt[win]
    records.append(int(yes.sum()));valid&=~yes
 Image.fromarray(new.reshape(2048,2048,3).round().clip(0,255).astype('B')).save(dest);return sum(records)
