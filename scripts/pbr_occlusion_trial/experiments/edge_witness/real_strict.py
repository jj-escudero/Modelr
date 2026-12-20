"""Offline material fusion on recorded independent decoder outputs. Leaves observed high-confidence anchors alone in the graph stage."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from witness import consensus,blend
def inputs(tiles,w,obsdir):
 ids=np.fromfile(w/'index.bin',np.int32)
 obs=[];front=[];qual=[];ws=[]
 for i,im in enumerate(tiles):
  side=len(im);data=np.fromfile(w/f'view{i}.bin',np.float32).reshape(side,side,8);z=data[:,:,6];m=data[:,:,7]>0
  y,x,weight=np.fromfile(obsdir/f'obs{i}.bin',np.float32).reshape(-1,3).T
  yy,xx=np.indices(m.shape);edge=np.zeros_like(m)
  for dy,dx in [(0,1),(0,-1),(-1,0),(1,0)]:
   oy=np.clip(yy+dy,0,side-1);ox=np.clip(xx+dx,0,side-1)
   edge|=m&m[oy,ox]&(z[oy,ox]-z>.025)
  _,ij=nd.distance_transform_edt(~edge,return_indices=True);ey,ex=ij
  fy=ey.copy();fx=ex.copy();peak=z[ey,ex].copy()
  for dy,dx in [(0,2),(0,-2),(-2,0),(2,0),(-2,2),(2,-2)]:
   oy=np.clip(ey+dy,0,side-1);ox=np.clip(ex+dx,0,side-1);take=m[oy,ox]&(z[oy,ox]>peak)
   peak=np.where(take,z[oy,ox],peak);fy=np.where(take,oy,fy);fx=np.where(take,ox,fx)
  yi=np.clip(np.rint(y).astype(int),0,side-1);xi=np.clip(np.rint(x).astype(int),0,side-1)
  dist=nd.distance_transform_edt(m&~edge)
  obs.append(np.stack([nd.map_coordinates(im[:,:,k],[y,x],order=1,mode='nearest') for k in (1,2)],1))
  layer=im[fy[yi,xi],fx[yi,xi],1:].copy();layer[peak[yi,xi]-z[yi,xi]<.04]=-1000;front.append(layer)
  qual.append(np.minimum(1,dist[yi,xi]/6).astype('f'));ws.append(weight)
 return [np.stack(v,1) for v in (obs,ws,qual,front)]
def run(work,obsdir,sheet,orig,out):
 rd=lambda f: np.array(Image.open(f).convert('RGB')).astype('f')
 tile=rd(sheet);side=len(tile);assert tile.shape==(side,side*6,3)
 ids=np.fromfile(work/'index.bin',np.int32)
 tiles=np.split(tile,6,axis=1)
 d,w,q,f=inputs(tiles,work,obsdir)
 from surface_strict import correct
 repaired=[]
 for i,im in enumerate(tiles):
  v=np.fromfile(work/f'view{i}.bin',np.float32).reshape(side,side,8)
  copy=im.copy();copy[:,:,1:]=correct(im[:,:,1:],v);repaired.append(copy)
 dd,_,_,ff=inputs(repaired,work,obsdir)
 target=rd(orig);old=target.reshape(-1,3)[ids,1:];delta=np.zeros_like(old);recon=np.zeros_like(old)
 for s in np.array_split(np.arange(len(ids)),80):
  a,b,c,g=d[s],w[s],q[s],f[s];base=blend(a,b);recon[s]=base
  delta[s]=blend(dd[s],consensus(dd[s],b,c,ff[s]))-base
 valid=w.sum(1)>1e-8
 print('raster check, max-channel residual mean / median / p95',np.abs(old-recon).max(1)[valid].mean(),np.quantile(np.abs(old-recon).max(1)[valid],[.5,.95]))
 print('observed',valid.sum(),'corrected >10',int((abs(delta).max(1)>10).sum()),'single camera',int(((w>1e-8).sum(1)==1).sum()))
 target.reshape(-1,3)[ids,1:]+=delta
 Image.fromarray(target.clip(0,255).round().astype(np.uint8)).save(out)
