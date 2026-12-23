"""Experimental, bidirectional, masked reference-to-mesh registration.
Flow is diagnostic; no reference pixel is evidence merely because it can be warped."""
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from PIL import Image
from material_vote import keys,rgb
import argparse
def features(im,mask):
 lum=np.mean(im,axis=2)/255.
 fill=nd.distance_transform_edt(~mask,return_distances=False,return_indices=True)
 lum=lum[tuple(fill)].astype('f')
 out=[]
 for s in (2,7):
  mean=nd.gaussian_filter(lum,s);var=np.maximum(nd.gaussian_filter(lum**2,s)-mean**2,0)
  out.append(np.clip((lum-mean)/np.sqrt(var+.0025),-2,2))
 sd=nd.distance_transform_edt(mask)-nd.distance_transform_edt(~mask)
 return np.stack([out[0],out[1]*.8,np.clip(sd/8,-2,2)],axis=0).astype('f')
def sample_grid(a,p):
 if a.ndim==2:return nd.map_coordinates(a,p,order=1,mode='nearest',prefilter=False)
 return np.stack([sample_grid(x,p) for x in a])
def flow(a,b):
 # Local robust Gauss-Newton on a pyramid, with smoothed updates. Result maps a→b.
 d=None
 for stride in [4,2,1]:
  filt=lambda im:nd.gaussian_filter(im,(0,stride*.55,stride*.55))[:,::stride,::stride]
  A=filt(a);B=filt(b);shape=A.shape[1:];grid=np.indices(shape,dtype='f')
  if d is None:d=np.zeros_like(grid)
  else:d=2*sample_grid(d,grid/2)
  gy,gx=np.gradient(B,axis=(1,2))
  for step in range(12):
   coord=grid+d;delta=A-sample_grid(B,coord);Y=sample_grid(gy,coord);X=sample_grid(gx,coord)
   wt=1/np.maximum(1,abs(delta)*2)
   avg=lambda x:nd.gaussian_filter(np.sum(x,axis=0),3.2)
   yy=avg(Y*Y*wt)+.0015;xx=avg(X*X*wt)+.0015;xy=avg(X*Y*wt)
   by=avg(Y*wt*delta);bx=avg(X*wt*delta);det=yy*xx-xy*xy
   update=np.stack([(xx*by-xy*bx)/det,(yy*bx-xy*by)/det]).clip(-1,1)
   d=nd.gaussian_filter(d+.8*update,(0,1.3,1.3))
 return d
def register(old,ref,mo,mr):
 a,b=features(old,mo),features(ref,mr)
 f=flow(a,b);r=flow(b,a);grid=np.indices(mo.shape,dtype='f');p=grid+f
 cycle=np.linalg.norm(f+sample_grid(r,p),axis=0)
 y,x=f;yy,yx=np.gradient(y);xy,xx=np.gradient(x);det=(1+yy)*(1+xx)-xy*yx
 aligned=sample_grid(ref.transpose(2,0,1),p).transpose(1,2,0)
 mask=sample_grid(mr.astype('f'),p)>.98
 # Local agreement on broad features; avoid the points determining the high-frequency residual.
 A=a[1];B=sample_grid(b[1],p)
 avg=lambda u:nd.gaussian_filter(u,5)
 corr=(avg(A*B)-avg(A)*avg(B))/np.sqrt((avg(A*A)-avg(A)**2).clip(.002)*(avg(B*B)-avg(B)**2).clip(.002))
 conf=(cycle<2.5)&(det>.55)&(det<1.8)&(corr>.50)&(nd.distance_transform_edt(mask&mo)>3)
 return aligned,conf,f,cycle,corr
def main(cams,out,views=None):
 out.mkdir(exist_ok=False)
 for k in (views or keys):
  if not (cams/f'{k}-ref.png').exists():continue
  old=rgb(cams/f'{k}-albedo.png');ref=rgb(cams/f'{k}-ref.png')
  uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);mo=uv[:,:,3]>0;mr=np.array(Image.open(cams/f'{k}-mask.png').convert('L'))>232
  aligned,conf,f,cycle,corr=register(old,ref,mo,mr)
  np.savez_compressed(out/f'{k}.npz',flow=f,confidence=conf,cycle=cycle,correlation=corr)
  Image.fromarray(aligned.round().astype('B')).save(out/f'{k}-ref.png')
  Image.fromarray(conf.astype('B')*255).save(out/f'{k}-confidence.png')
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['cams','out']:p.add_argument(k,type=Path)
 p.add_argument('--views',nargs='+')
 main(**vars(p.parse_args()))
