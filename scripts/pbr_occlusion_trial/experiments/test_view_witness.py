"""Controlled multi-view corruption challenge using real mesh rasterizations, not inferred ground truth."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree
import sys
def consensus(mat,weight,quality,front):
 # Anchors vote by geometric quality, not by whether metal is bright or matte.
 clean=(quality>=.8)&(weight>1e-8)
 a=weight*clean
 # Test agreement on BOTH material channels, never choose a majority of occluded cameras.
 gap=np.max(abs(mat[:,:,None,:]-mat[:,None,:,:]),axis=3)
 support=((gap<=24)*a[:,None,:]).sum(2)
 winner=support.argmax(1); ix=np.arange(len(mat));good=support[ix,winner]>=.8*a.sum(1)
 ref=mat[ix,winner];bad=(np.max(abs(mat-ref[:,None,:]),axis=2)>24)&(quality<.8)
 veto=good[:,None]&bad&(a.sum(1)[:,None]>1e-8)
 # Independent witness from the nearer depth layer. Mere disagreement is insufficient.
 vec=front-ref[:,None,:]; diff=mat-ref[:,None,:]; denom=np.sum(vec**2,axis=2)
 frac=np.sum(diff*vec,axis=2)/np.maximum(denom,1)
 residual=np.max(abs(diff-frac[:,:,None]*vec),axis=2)
 veto &= (frac>.30)&(frac<1.17)&(residual<14)&(denom>28**2)&(front[:,:,0]>=0)
 return weight*(~veto)
def blend(v,w):return (v*w[:,:,None]).sum(1)/np.maximum(1e-12,w.sum(1)[:,None])
def run(w,atlas,salt,tag):
 pos=np.fromfile(w/'pos.bin',np.float32).reshape(-1,3)
 norm=np.fromfile(w/'nrm.bin',np.float32).reshape(-1,3);norm/=np.maximum(1e-8,np.linalg.norm(norm,axis=1,keepdims=True))
 ids=np.fromfile(w/'index.bin',np.int32)
 perm=np.random.default_rng(salt).permutation(len(pos));sel=perm[:min(250000,len(ids))]
 tree=cKDTree(pos[::4]); world=pos[sel];nrm=norm[sel];samples=[[],[]];weights=[];qualities=[];frontmaps=[[],[]]
 for cam in range(6):
  v=np.fromfile(w/f'view{cam}.bin',np.float32).reshape(512,512,8);z=v[:,:,6];m=v[:,:,7]>0
  y,x=np.where(m);k=np.arange(0,len(y),13)
  coef=np.linalg.lstsq(np.c_[v[y[k],x[k],:3],np.ones(len(k))],np.c_[y[k],x[k],z[y[k],x[k]]],rcond=None)[0].astype('f')
  q=world@coef[:3]+coef[3];yp,xp=np.clip(np.rint(q[:,:2]),0,511).astype(int).T
  facing=np.maximum(0,-nrm@coef[:3,2]);vis=m[yp,xp]&(abs(z[yp,xp]-q[:,2])<.025)&(facing>.25)
  weights.append(vis*facing**6*[1,.1,.5,.1,.05,.05][cam])
  color=np.zeros((512,512,2),'f');_,back=tree.query(v[y,x,:3]);color[y,x]=atlas[ids[back*4]]
  # Independent generator: optical footprint spilled from the closer side; randomly vary radius by camera.
  yy,xx=np.indices(m.shape);best=np.where(m,z,-100);sy=yy.copy();sx=xx.copy()
  for dy,dx in [(0,1),(0,-1),(-1,0),(1,0),(-1,1),(1,-1),(-1,-1),(1,1)]:
   r=2+(cam+salt)%4
   oy=np.clip(yy+dy*r,0,511);ox=np.clip(xx+dx*r,0,511)
   take=m[oy,ox]&(z[oy,ox]>best);best=np.where(take,z[oy,ox],best);sy=np.where(take,oy,sy);sx=np.where(take,ox,sx)
  contam=(best-z>.045)&m
  corrupt=color.copy();corrupt[contam]=.12*color[contam]+.88*color[sy[contam],sx[contam]]
  # Independent visibility test operates only on adjacent depth jumps/silhouette.
  edge=np.zeros_like(m)
  for dy,dx in [(0,1),(0,-1),(-1,0),(1,0)]:
   oy=np.clip(yy+dy,0,511);ox=np.clip(xx+dx,0,511)
   edge|=m&m[oy,ox]&(z[oy,ox]-z>.025)
  # Look for foreground evidence along the nearest measured depth cliff, not the
  # offsets/radius used by the corruption generator.
  _,ij=nd.distance_transform_edt(~edge,return_indices=True)
  ey,ex=ij;fy=ey.copy();fx=ex.copy();peak=z[ey,ex].copy()
  for dy,dx in [(0,2),(0,-2),(-2,0),(2,0),(-2,2),(2,-2)]:
   oy=np.clip(ey+dy,0,511);ox=np.clip(ex+dx,0,511);take=m[oy,ox]&(z[oy,ox]>peak)
   peak=np.where(take,z[oy,ox],peak);fy=np.where(take,oy,fy);fx=np.where(take,ox,fx)
  for li,im in zip(frontmaps,[color,corrupt]):
   front=im[fy[yp,xp],fx[yp,xp]].copy();front[peak[yp,xp]-q[:,2]<.04]=-1000;li.append(front)
  dist=nd.distance_transform_edt(m&~edge)
  qualities.append(np.minimum(1,dist[yp,xp]/6))
  for li,im in zip(samples,[color,corrupt]):li.append(im[yp,xp])
 c,d=[np.stack(a,1) for a in samples];w=np.stack(weights,1);q=np.stack(qualities,1)
 base=blend(d,w);truth=blend(c,w)
 repaired=blend(d,consensus(d,w,q,np.stack(frontmaps[1],1)));null=blend(c,consensus(c,w,q,np.stack(frontmaps[0],1)));valid=w.sum(1)>1e-8
 err=lambda x:np.max(abs(x-truth),axis=1)
 mask=valid&(err(base)>10)
 print(tag,'seen',valid.sum(),'true spill>10',mask.sum(),'MAE(spill)',round(err(base)[mask].mean(),2),'->',round(err(repaired)[mask].mean(),2),'fixed',int((mask&(err(repaired)<err(base)-1)).sum()),'worse',int((mask&(err(repaired)>err(base)+1)).sum()),'clean edits>10',int((valid&(err(null)>10)).sum()),flush=True)
if __name__=='__main__':
 import argparse
 q=argparse.ArgumentParser(description=__doc__)
 q.add_argument("geometry",type=Path,help="Directory containing normalized pos/nrm/index and six view*.bin files")
 q.add_argument("atlas",type=Path,help="PBR PNG: G roughness, B metal")
 q.add_argument("--pattern",action="store_true",help="Replace material with procedural matte/polished bands")
 q.add_argument("--seed",type=int,default=113)
 args=q.parse_args();w=args.geometry
 r=np.asarray(Image.open(args.atlas).convert('RGB')).reshape(-1,3)[:,1:3]
 if args.pattern:
  ids=np.fromfile(w/'index.bin',np.int32);pos=np.fromfile(w/'pos.bin',np.float32).reshape(-1,3)
  r=np.zeros(r.shape,'f');r[ids]=np.where((np.sin(pos[:,0]*80+pos[:,2]*31)>0)[:,None],[230,4],[32,190])
 run(w,r,args.seed,args.atlas.stem)
