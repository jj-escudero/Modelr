"""Experimental fit of per-region neural albedo amplitude and neutral offset.
Only accepts image Jacobians measured on a fixed physical rendering rig. This
is a *proposal*, not an acceptance test: secants do not certify a new material.
Layouts: J[..., RGB, 2G] = [G native neural deltas, G brightness derivatives].
No target-region labels. Preserve each visible pixel's colour AND each detail
sample independently; a large region's progress cannot buy a worse bound."""
from itertools import product
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
def l1_halfspaces(err,jac,valid,budget):
 err,jac,valid=np.asarray(err),np.asarray(jac),np.asarray(valid)
 if valid.dtype!=bool or err.shape!=(*valid.shape,3) or jac.shape[:-1]!=err.shape or not np.isfinite(budget) or budget<=0:raise ValueError('bad observations')
 e=err[valid];D=jac[valid]
 if not np.isfinite(e).all() or not np.isfinite(D).all():raise ValueError('nonfinite visible sample')
 risky=np.abs(D).sum((1,2))>=3*budget-1e-5;e=e[risky];D=D[risky]
 sections=[]
 for corner in product((-1,1),repeat=3):
  v=np.asarray(corner,'f');M=np.einsum('c,nck->nk',v,D);b=np.abs(e).sum(1)+3*budget-(e*v).sum(1)
  active=abs(M).sum(1)>=b-1e-5;sections.append((M[active],b[active]))
 return sections
def bounded_l1_drift(A,b,bounds,amplitude,retained,M,start,*,tolerance=1e-7):
 """Minimise *mean* absolute drift on the max-amplitude face. A single
 epigraph variable replaces one per pixel. Each cut is a global supporting
 plane of the exact L1 objective; the LP lower bound certifies termination.
 M is not sampled, and all original colour/detail inequalities remain hard.
 """
 k=len(start);M=np.asarray(M,dtype=float);h=len(M)
 if not h or tolerance<=0:raise ValueError("missing drift rows or tolerance")
 best=np.array(start,copy=True);value=float(np.abs(M@best).mean())
 # Start only with a feasible upper bound. After each lower-bound solve,
 # separate any violated real hard planes before accepting the solution.
 base=np.c_[A,np.zeros(len(A))];active=[];enrolled=np.zeros(len(A),bool)
 eq=np.r_[amplitude,0.][None];cuts=[];candidate=best
 for iteration in range(512):
  signal=M@candidate
  cuts.append(np.r_[np.sign(signal)@M/h,-1.])
  while True:
   aub=np.vstack((base[active],np.array(cuts)));rhs=np.r_[b[active],np.zeros(len(cuts))]
   r=linprog(np.r_[np.zeros(k),1.],A_ub=aub,b_ub=rhs,A_eq=eq,b_eq=[retained],bounds=list(bounds)+[(0,None)],method="highs")
   if not r.success:raise RuntimeError(r.message)
   candidate=r.x[:k];viol=A@candidate-b
   bad=np.flatnonzero((viol>1e-7)&~enrolled)
   if not len(bad):break
   # At most 24 new planes per round, never delete an enrolled constraint.
   keep=bad[np.argsort(viol[bad],kind="stable")[-24:]];active.extend(keep.tolist());enrolled[keep]=True
  if np.max(viol)>2e-6:raise RuntimeError("safety bound not reproduced")
  val=float(np.abs(M@candidate).mean())
  if val<value:best=candidate.copy();value=val
  if value-r.fun<=tolerance*max(1.,value):return best
 raise RuntimeError("unable to certify minimum brightness drift")

def regional_fit(groups,sections,mean_rows):
 """First retain learned changes subject to hard bounds. At the same total
 amplitude minimize predicted intensity drift, not photographic intensity."""
 g=groups;k=2*g;M=np.asarray(mean_rows,dtype=float)
 if g<1 or M.ndim!=2 or M.shape[1]!=k or not np.isfinite(M).all():raise ValueError('invalid basis')
 H=np.zeros((2*g,k))
 for j in range(g):
  H[2*j,j]=H[2*j+1,j]=-1;H[2*j,g+j]=1;H[2*j+1,g+j]=-1
 A=np.vstack([q for q,b in sections]+[H]);b=np.concatenate([b for q,b in sections]+[np.zeros(len(H))])
 if A.shape[1]!=k or b.shape!=(len(A),) or not np.isfinite(A).all() or not np.isfinite(b).all() or b.min() < -1e-5:raise ValueError('unsafe/missing identity')
 bounds=[(0,1)]*g+[(-1,1)]*g;s=np.r_[np.ones(g),np.zeros(g)]
 first=linprog(-s,A_ub=A,b_ub=b,bounds=bounds,method='highs')
 if not first.success:raise RuntimeError(first.message)
 if len(M)>2048:
  x=bounded_l1_drift(A,b,bounds,s,s@first.x,M,first.x)
 elif len(M):
  h=len(M);eye=-sparse.eye(h);au=sparse.vstack((sparse.hstack((A,sparse.csr_matrix((len(A),h)))),sparse.hstack((M,eye)),sparse.hstack((-M,eye))),format='csr')
  second=linprog(np.r_[np.zeros(k),np.ones(h)],A_ub=au,b_ub=np.r_[b,np.zeros(2*h)],A_eq=sparse.csr_matrix(np.r_[s,np.zeros(h)][None]),b_eq=[s@first.x],bounds=bounds+[(0,None)]*h,method='highs')
  if not second.success:raise RuntimeError(second.message)
  x=second.x[:k]
 else:x=first.x
 if np.max(A@x-b)>2e-5 or abs(s@(x-first.x))>2e-5:raise ValueError('infeasible fit')
 return x
