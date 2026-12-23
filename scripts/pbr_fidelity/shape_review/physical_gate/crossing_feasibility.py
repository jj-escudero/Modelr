"""Screening for a physically MEASURED local linear basis, not actual material
acceptance. A smaller regression budget cannot be traded for more crossings.
Every returned witness is for its own ray; they cannot be combined by union."""
from itertools import product
import numpy as np
from scipy.optimize import linprog
CORNERS=np.array(list(product((-1,1),repeat=3)),dtype='d')
def crossing_planes(error,jac,threshold):
 e=np.asarray(error,dtype='d');J=np.asarray(jac,dtype='d')
 if e.shape[-1:]!=(3,) or J.shape[:-1]!=e.shape or J.shape[-1]%2 or J.shape[-1]==0 or threshold<=0 or not np.isfinite(threshold) or not np.isfinite(e).all() or not np.isfinite(J).all():raise ValueError('invalid colour secant')
 return np.einsum('ic,...ck->...ik',CORNERS,J),3*threshold-np.einsum('ic,...c->...i',CORNERS,e)
def possible_box(error,jac,threshold):
 H,b=crossing_planes(error,jac,threshold);g=H.shape[-1]//2
 # Exact minimum of EACH individual plane for 0<=a<=1, |h|<=a;
 # satisfying these eight separate bounds is necessary, not sufficient.
 minimum=np.minimum(0,H[...,:g]-np.abs(H[...,g:])).sum(-1)
 return (minimum<=b+1e-8).all(-1)
class Feasibility:
 def __init__(self,groups,sections):
  g=int(groups);assert g>0;self.k=2*g;M=np.zeros((2*g,self.k))
  for j in range(g):
   M[2*j,j]=M[2*j+1,j]=-1;M[2*j,g+j]=1;M[2*j+1,g+j]=-1
  self.H=np.vstack([M]+[q for q,b in sections]);self.b=np.concatenate([np.zeros(2*g)]+[v for _,v in sections])
  if self.H.shape!=(len(self.b),self.k) or not np.isfinite(self.H).all() or not np.isfinite(self.b).all() or self.b.min()< -1e-5:raise ValueError('unsafe constraint set')
  self.bounds=[(0,1)]*g+[(-1,1)]*g
 def witness(self,error,jac,threshold=18):
  H,b=crossing_planes(np.atleast_2d(error),np.asarray(jac).reshape(-1,3,self.k),threshold)
  H=np.vstack((self.H,H.reshape(-1,self.k)));b=np.r_[self.b,b.ravel()]
  r=linprog(np.zeros(self.k),A_ub=H,b_ub=b,bounds=self.bounds,method='highs')
  if r.status==2:return None
  if not r.success or np.max(H@r.x-b)>1e-5:raise ValueError('uncertified solver output')
  return r.x
 def coordinate_bounds(self):
  """Independent extrema over the complete budget. Only used to rule out
  impossible rays; a corner of this new box need not itself be feasible."""
  lo=[];hi=[]
  for unit in np.eye(self.k):
   for sd,buf in ((1,lo),(-1,hi)):
    r=linprog(sd*unit,A_ub=self.H,b_ub=self.b,bounds=self.bounds,method='highs')
    if not r.success:raise RuntimeError('missing safe coordinate bound')
    buf.append(sd*r.fun)
  return np.array(lo)-1e-6,np.array(hi)+1e-6
def possible_bounded(error,jac,threshold,lo,hi):
 H,b=crossing_planes(error,jac,threshold)
 lo,hi=np.asarray(lo),np.asarray(hi)
 if lo.shape!=hi.shape or lo.shape!=(H.shape[-1],) or not np.isfinite(lo).all() or not np.isfinite(hi).all() or (lo>hi).any():raise ValueError('invalid bounds')
 minimum=np.where(H<0,H*hi,H*lo).sum(-1)
 return (minimum<=b+1e-8).all(-1)
