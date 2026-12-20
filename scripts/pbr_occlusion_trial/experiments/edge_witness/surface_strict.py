"""Conservative single-camera correction: trace material samples along depth-continuous rays."""
import numpy as np
from scipy import ndimage as nd
def correct(im,geom):
 z=geom[:,:,6];mask=geom[:,:,7]>0;n=len(z)
 yy,xx=np.indices(z.shape);edge=np.zeros_like(mask);fz=z.copy();fy=yy.copy();fx=xx.copy()
 dirs=[(0,1),(0,-1),(-1,0),(1,0),(-1,1),(1,-1),(-1,-1),(1,1)]
 for dy,dx in dirs:
  y=np.clip(yy+dy,0,n-1);x=np.clip(xx+dx,0,n-1)
  take=mask&mask[y,x]&(z[y,x]-z>.024)&(z[y,x]>fz)
  edge|=take;fz=np.where(take,z[y,x],fz);fy=np.where(take,y,fy);fx=np.where(take,x,fx)
 if not np.any(edge):return im.copy()
 dist,ij=nd.distance_transform_edt(~edge,return_indices=True);ey,ex=ij
 risk=mask&(dist<6)&(abs(z-z[ey,ex])<.025)
 clean=mask&(dist>6)&(nd.distance_transform_edt(mask)>2)
 y,x=np.where(risk);occl=im[fy[ey[y,x],ex[y,x]],fx[ey[y,x],ex[y,x]]];obs=im[y,x]
 votes=np.zeros((len(y),8,2),'f');valid=np.zeros((len(y),8),bool)
 for k,(dy,dx) in enumerate(dirs):
  alive=np.ones(len(y),bool);last=z[y,x]
  for step in range(1,17):
   sy=np.clip(y+dy*step,0,n-1);sx=np.clip(x+dx*step,0,n-1)
   dep=z[sy,sx];alive &= mask[sy,sx]&(abs(dep-last)<.012)&(abs(dep-z[y,x])<.052)
   ok=alive&clean[sy,sx]&~valid[:,k];votes[ok,k]=im[sy[ok],sx[ok]];valid[ok,k]=True;last=dep
 take=valid.sum(1)>=4
 if not np.any(take):return im.copy()
 v=np.where(valid[take,:,None],votes[take],np.nan);target=np.nanmedian(v,axis=1)
 spread=np.nanmax(abs(v-target[:,None,:]),axis=(1,2))
 vec=occl[take]-target;delta=obs[take]-target;denom=(vec**2).sum(1)
 frac=(delta*vec).sum(1)/np.maximum(denom,1)
 unexplained=abs(delta-frac[:,None]*vec).max(1)
 yes=(spread<6)&(denom>32**2)&(frac>.55)&(frac<1.17)&(unexplained<6)
 # Preserve the input finish if it can be followed across the same depth layer
 # to an interior observation. Bin overlap avoids a fixed material codebook.
 proposed=np.zeros(mask.shape,bool);proposed[y[take][yes],x[take][yes]]=1
 for offset in (0,20):
  band=((im+offset)//40).astype(int);code=band[:,:,0]*9+band[:,:,1]
  for material in np.unique(code[proposed]):
   region=(code==material)&mask
   # Only search bounding boxes around this candidate material.
   ys,xs=np.where(proposed&(code==material))
   if not len(xs):continue
   b=(slice(max(0,ys.min()-20),min(n,ys.max()+21)),slice(max(0,xs.min()-20),min(n,xs.max()+21)))
   rr=region[b];zz=z[b];reachable=(clean&region)[b].copy()
   for _ in range(16):
    after=reachable.copy()
    for axis in (0,1):
     l=[slice(None)]*2;r=l.copy();l[axis]=slice(None,-1);r[axis]=slice(1,None);l,r=tuple(l),tuple(r)
     allow=abs(zz[l]-zz[r])<.014
     after[l]|=reachable[r]&allow
     after[r]|=reachable[l]&allow
    after&=rr
    if np.array_equal(after,reachable):break
    reachable=after
   proposed[b]&=~reachable
 yes &= proposed[y[take],x[take]]
 out=im.copy();out[y[take][yes],x[take][yes]]=target[yes];return out
