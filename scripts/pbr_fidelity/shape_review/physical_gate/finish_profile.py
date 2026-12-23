"""Profile unknown finish with the SAME physical mixture in both cameras and
all color channels. Corners are ACTUAL forward renders for each candidate,
not inversions of photographed color. Finite grid is a tested nuisance set,
not a bound on every BRDF. Return nomination only, not a paint decision."""
import numpy as np
from .measure import srgb
def nomination(base,offer,photo,*,chunk=1024):
 x,y,g=map(np.asarray,(base,offer,photo))
 if x.ndim!=4 or x.shape!=y.shape or x.shape[1]<2 or x.shape[2:]!=(4,3) or g.shape!=x.shape[:2]+(3,) or not all(np.isfinite(v).all() for v in (x,y,g)) or np.any((g<0)|(g>255)) or chunk<1:raise ValueError('invalid registered physical response')
 h=np.linspace(0,1,9,dtype='f');m,r=np.meshgrid(h,h,indexing='ij')
 ws=np.stack(((1-m)*(1-r),(1-m)*r,m*(1-r),m*r),-1).reshape(81,4)
 keys=('permit','base','offer','worstImprovement','profileGain','baseProfile','offerProfile');results={k:[] for k in keys}
 for j in range(0,len(g),chunk):
  sl=slice(j,j+chunk);target=g[sl,None]
  def error(a):
   # [point,finish,camera], sensor clipping only AFTER mixing scene radiance
   return abs(srgb(np.einsum('nvfc,qf->nqvc',a[sl],ws,optimize=True))-target).mean(-1)
  a,b=error(x),error(y);ea,eb=a.mean(2),b.mean(2);ia=ea.argmin(1);ib=eb.argmin(1);i=np.arange(len(a));lo=ea[i,ia];to=eb[i,ib]
  near=(ea<=lo[:,None]+2)|(eb<=to[:,None]+2);worst=np.where(near[:,:,None],a-b,np.inf).min((1,2))
  permit=(lo>4)&(lo-to>3)&(worst>3)&(target<254).all((1,2,3))
  for k,v in zip(keys,(permit,lo,to,worst,lo-to,ia,ib)):results[k].append(v)
 return {k:np.concatenate(v) for k,v in results.items()}
