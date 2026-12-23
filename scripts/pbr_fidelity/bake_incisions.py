"""Revert bounded B0→B1 dark incisions INSIDE an extant highlight if reference context supports B0.
The guide only vetoes/accepts. Restores the actual previous RGB stage; no reference projection."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from material_vote import keys, sample, rgb
from occlusion_repair import image_format

def preflight(job):
 for name in ('bake0.png','bake1.png','albedo.png'):
  image_format(job/name,(2048,2048))
 for i in range(len(keys)):
  for prefix in ('original','corrected'):
   image_format(job/f'{prefix}{i}.png',(512,512))

def detect(a,b,base,g,ok):
 delta=(a-b).mean(2);l=a.mean(2);gl=g.mean(2);z,n=nd.label(delta>15);items=nd.find_objects(z);mask=np.zeros_like(l);rec=[]
 for lab,sl in enumerate(items,1):
  if not sl:continue
  ys,xs=np.where(z[sl]==lab);ys+=sl[0].start;xs+=sl[1].start;N=len(ys)
  if not 2<=N<=30 or max(np.ptp(xs),np.ptp(ys))>9 or not ok[ys,xs].all():continue
  cy,cx=round(float(ys.mean())),round(float(xs.mean()));Y,X=np.mgrid[-9:10,-9:10];y,x=cy+Y,cx+X;R=np.hypot(X,Y)
  t=l[y,x];s=np.isin(y*l.shape[1]+x,ys*l.shape[1]+xs);core=nd.binary_dilation(s,iterations=1)&~s;ring=(R>6)&(R<=9)
  anchor=t[s].mean();dr=float(np.median(delta[ys,xs]));current=float(np.median((a-base)[ys,xs].mean(1)))
  if dr<22 or current<.45*dr or abs(np.median(t[core])-anchor)>18 or anchor-np.median(t[ring])<25:continue
  # Require the bright centre to be surrounded, rather than a bright half-plane next to a legitimate seam.
  phi=((np.arctan2(Y,X)+np.pi)*4/np.pi).astype(int)%8
  if sum(anchor-np.median(t[ring&(phi==z)])>18 for z in range(8))<7:continue
  # Sector medians can overlook a narrow rail which exits through one sector.
  rid,_=nd.label(t>np.median(t[ring])+.45*(anchor-np.median(t[ring])))
  seeded=np.unique(rid[s]);edge=np.unique(np.r_[rid[0],rid[-1],rid[:,0],rid[:,-1]])
  if np.intersect1d(seeded[seeded!=0],edge).size:continue
  context=(R<=8)&~nd.binary_dilation(s,iterations=2)
  def score(t,v):
   aa=t[context]-np.mean(t[context]);bb=v[context]-np.mean(v[context]);return float(aa@bb/max(.001,np.linalg.norm(aa)*np.linalg.norm(bb)))
  fits=[]
  for dy in range(-7,8):
   for dx in range(-7,8):
    v=gl[y+dy,x+dx];fits.append((score(t,v),float(np.mean(v[core])-np.mean(v[s])),float(np.mean(v[s])-np.median(v[ring]))))
  top=max(r[0] for r in fits);best=[r for r in fits if r[0]>=top-.03]
  if top<.65 or max(r[1] for r in best)>max(8,.32*dr) or min(r[2] for r in best)<12:continue
  mask[ys,xs]=1;rec.append([cy,cx,N,round(dr,1),round(top,3)])
 return nd.maximum_filter(mask,3),rec
def run(job,cams,base,out):
 out.mkdir(exist_ok=False);a,b,c=[rgb(p) for p in (job/'bake0.png',job/'bake1.png',base)]
 idx=np.fromfile(job/'index.bin','i4');gain=np.zeros(len(idx),'f');records={}
 for i,k in enumerate(keys):
  if not (cams/f'{k}-ref.png').exists():continue
  uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);y,x=uv[...,1]*2047,uv[...,0]*2047
  ok=(nd.distance_transform_edt((uv[...,3]>0)&(np.asarray(Image.open(cams/f'{k}-mask.png').convert('L'))>245))>10)
  ok[:18]=False;ok[-18:]=False;ok[:,:18]=False;ok[:,-18:]=False
  ms,records[k]=detect(*[sample(q,y,x) for q in (a,b,c)],rgb(cams/f'{k}-ref.png'),ok)
  if not ms.any():continue
  yy,xx,wt=np.memmap(job/f'obs{i}.bin','f','r').reshape(-1,3).T
  val=nd.map_coordinates(ms,[yy,xx],order=1,mode='nearest')*(wt>0)
  if val.any():
   rr=np.flatnonzero(val>0);original=lambda ii,r,z:sample(rgb(job/f'{z}{ii}.png'),*np.memmap(job/f'obs{ii}.bin','f','r').reshape(-1,3)[r,:2].T)
   ci=original(i,rr,'original');untouched=abs(ci-original(i,rr,'corrected')).max(1)<5
   agreed=np.zeros(len(rr),bool)
   for jj in range(6):
    if jj==i:continue
    obs=np.memmap(job/f'obs{jj}.bin','f','r').reshape(-1,3)[rr]
    p=original(jj,rr,'original');q=original(jj,rr,'corrected')
    agreed|=(obs[:,2]>wt[rr])&(abs(ci-p).max(1)<24)&((p-q).mean(1)>25)
   val[rr]*=untouched&agreed
  gain=np.maximum(gain,val)
 aa,bb,cc=[q.reshape(-1,3)[idx] for q in (a,b,c)];v=aa-bb;den=(v*v).sum(1)
 # Remove only the component still present in C; preserve later changes in orthogonal colour directions.
 frac=np.clip(((aa-cc)*v).sum(1)/np.maximum(den,1),0,1)
 gain*=frac*np.clip((v.mean(1)-5)/12,0,1)
 # Never undo a single texel changed since this generation was archived.
 gain[np.any(rgb(job/'albedo.png').reshape(-1,3)[idx]!=cc,axis=1)]=0
 c.reshape(-1,3)[idx]=np.clip(cc+(gain[:,None]*v),0,255)
 pixels=c.round().astype('B')
 Image.fromarray(pixels).save(out/'albedo.png')
 report={'testigos_yx':records,'texels_modificados':int(np.any(pixels.reshape(-1,3)[idx]!=cc,axis=1).sum())}
 (out/'testigos.json').write_text(json.dumps(report,indent=2))
 return report
