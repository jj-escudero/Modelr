"""Synchronise stale UV padding only; never repaint a surface sample.
The previous atlas proves the gutter once matched the same chart before a local edit."""
from pathlib import Path
import numpy as np,json,sys
from scipy import ndimage as nd
from PIL import Image

from occlusion_repair import charts
def sync(old,cur,occupied,chart):
 delta=cur.astype('i2')-old.astype('i2');valid=occupied&(chart>=0)
 # Take the union of native and independent triangle coverage as protected.
 ext=~occupied&(chart<0);dirty=valid&np.any(delta!=0,2)
 q=ext&nd.binary_dilation(dirty,structure=np.ones((5,5),bool))&~np.any(delta!=0,2)
 yy,xx=np.where(q);h,w=valid.shape
 res=cur.copy()
 for start in range(0,len(yy),2000):
  y,x=yy[start:start+2000],xx[start:start+2000];dy,dx=np.mgrid[-3:4,-3:4];dy=dy.ravel();dx=dx.ravel();dist=dy*dy+dx*dx
  iy=y[:,None]+dy;ix=x[:,None]+dx;inside=(iy>=0)&(iy<h)&(ix>=0)&(ix<w);iy=iy.clip(0,h-1);ix=ix.clip(0,w-1)
  active=inside&occupied[iy,ix]&(dist<=10);owners=chart[iy,ix]
  first=np.where(active,owners,2**30).min(1);last=np.where(active,owners,-1).max(1)
  ok=(first==last)&(first>=0)&active.any(1)
  # Need multiple independent interior samples with the same prior pigment and consistent edit.
  near=active&(dist<=6)&valid[iy,ix];ds=np.where(near,dist,99).min(1);near&=(dist<=ds[:,None]+3)
  bg=old[y,x].astype('i2');values=delta[iy,ix];oldmatch=abs(old[iy,ix].astype('i2')-bg[:,None]).max(2)
  ok&=(near.sum(1)>=2)&(np.where(near,oldmatch,0).max(1)<=14)
  spread=np.where(near[...,None],values,-300).max(1)-np.where(near[...,None],values,300).min(1)
  ok&=(spread.max(1)<=12);weights=near/np.maximum(dist,1);inc=(values*weights[...,None]).sum(1)/weights.sum(1).clip(1e-8)[:,None]
  take=ok&(abs(inc).max(1)>1);res[y[take],x[take]]=np.clip(bg[take]+inc[take],0,255).round()
 return res
def run(job,old,cur,out):
 out.mkdir(exist_ok=False);load=lambda f:np.asarray(Image.open(f).convert('RGB'));a,b=load(old),load(cur);h,w=b.shape[:2]
 if a.shape!=b.shape or (h,w)!=(2048,2048):raise ValueError('Atlas incompatibles')
 ix=np.fromfile(job/'index.bin','i4');occ=np.zeros((h,w),bool);occ.ravel()[ix]=True;ch=charts(job/'mesh.tmesh',h,w);r=sync(a,b,occ,ch);changed=np.any(r!=b,2);assert not(changed&(occ|(ch>=0))).any()
 Image.fromarray(r).save(out/'albedo.png');(out/'informe.json').write_text(json.dumps(dict(cambiados=int(changed.sum()),superficie=int((changed&occ).sum()),maximo=int(abs(r.astype('i2')-b).max())),indent=2));print(out.name,(out/'informe.json').read_text())
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
