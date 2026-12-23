"""Common pigment across V already-corresponded model predictions (not votes).
The closest point of their convex hull to the origin obeys d·v_i >= ||d||²
for every donor. Opposed / unsupported proposals abstain. RGB may be negative;
the output is a displacement relative to the accepted albedo, never a photo."""
from itertools import combinations
import numpy as np
def common_delta(v):
 a=np.asarray(v,dtype=np.float64)
 if a.ndim!=3 or not 2<=a.shape[1]<=6 or a.shape[-1]!=3 or not np.isfinite(a).all():raise ValueError('expected [point, 2..6 visible views, RGB]')
 dot=lambda x,y:np.einsum('ij,ij->i',x,y)
 best=a[:,0].copy();dist=dot(best,best)
 def offer(q,ok=True):
  e=dot(q,q);sel=ok&(e<dist);best[sel]=q[sel];dist[sel]=e[sel]
 for i in range(1,a.shape[1]):offer(a[:,i])
 for i,j in combinations(range(a.shape[1]),2):
  b=a[:,i];u=a[:,j]-b;den=dot(u,u);t=np.divide(-dot(b,u),den,out=np.zeros_like(den),where=den>0).clip(0,1)
  offer(b+t[:,None]*u)
 for i,j,k in combinations(range(a.shape[1]),3):
  b=a[:,i];u=a[:,j]-b;w=a[:,k]-b
  U,W,M=dot(u,u),dot(w,w),dot(u,w);den=U*W-M*M;safe=(den>1e-14*U*W);ru=-dot(b,u);rw=-dot(b,w)
  t=np.divide(W*ru-M*rw,den,out=np.zeros_like(den),where=safe);s=np.divide(U*rw-M*ru,den,out=np.zeros_like(den),where=safe)
  offer(b+t[:,None]*u+s[:,None]*w,safe&(t>=0)&(s>=0)&(t+s<=1))
 # If origin is interior, its nearest boundary point cannot satisfy the
 # supporting plane inequality. Reject rather than trusting a tetrahedron
 # solve on singular configurations. Numerical ambiguity also abstains.
 mins=np.einsum('nic,nc->ni',a,best).min(axis=1)
 scale=np.square(a).sum(axis=2).max(axis=1);ok=(mins>0)&(dist>1e-14*scale)&(mins>=dist-1e-10*scale)
 best*=np.divide(mins,dist,out=np.zeros_like(dist),where=ok).clip(0,1)[:,None]
 return best.astype('f')
