"""Per-ray lower bound on RGB error in the convex hull of two measured
responses and the parent. Every pixel may pick its OWN coefficients. Thus
success is not achievable coverage of a single atlas and is never authority."""
from itertools import combinations
import numpy as np
def oracle(error,first,second):
 e,u,v=[np.asarray(z,'d') for z in (error,first,second)]
 if e.ndim!=2 or e.shape[1]!=3 or e.shape!=u.shape or e.shape!=v.shape or not all(np.isfinite(z).all() for z in (e,u,v)):raise ValueError('incompatible RGB responses')
 n=len(e);best=np.abs(e).mean(-1);xy=np.zeros((n,2))
 def offer(a,b):
  a,b=np.broadcast_arrays(np.broadcast_to(a,n),np.broadcast_to(b,n));ok=(a>=-1e-10)&(b>=-1e-10)&(a+b<=1+1e-10);a=np.where(ok,a,0);b=np.where(ok,b,0)
  score=np.abs(e+u*a[:,None]+v*b[:,None]).mean(-1);mask=ok&(score<best);best[mask]=score[mask];xy[mask]=np.column_stack((a,b))[mask]
 def ratio(t,d):return np.divide(t,d,out=np.full_like(t,np.nan),where=abs(d)>1e-12)
 offer(1,0);offer(0,1)
 for c in range(3):
  offer(ratio(-e[:,c],u[:,c]),0);offer(0,ratio(-e[:,c],v[:,c]))
 alone=best.copy()
 for c in range(3):
  b=ratio(-e[:,c]-u[:,c],v[:,c]-u[:,c]);offer(1-b,b)
 for i,j in combinations(range(3),2):
  det=u[:,i]*v[:,j]-u[:,j]*v[:,i];a=ratio(v[:,i]*e[:,j]-v[:,j]*e[:,i],det);b=ratio(u[:,j]*e[:,i]-u[:,i]*e[:,j],det);offer(a,b)
 return alone,best,xy
