"""Experimental shared attenuation on nonnegative partition-of-unity surface
nodes. Constraints concern pre-quantization changes at sampled calibration rays.
A sparse active-set LP keeps the objective of retaining the proposed pigment;
it does not program in the location of an eye, mouth or reference contour."""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def solve(C, lo, hi, amplitude, basis, *, max_rounds=80, batch=1500):
    C=sparse.csr_matrix(C,dtype=float);T=sparse.csr_matrix(basis,dtype=float)
    a,lo,hi=map(lambda x:np.asarray(x,float),(amplitude,lo,hi))
    if (T.shape[0]!=C.shape[1] or a.shape!=(T.shape[0],) or (a<0).any()
        or lo.shape!=(C.shape[0],) or hi.shape!=lo.shape or (lo>0).any() or (hi<0).any()
        or (T.data<0).any() or not np.allclose(T.sum(1).A1,1,rtol=0,atol=1e-6)
        or not all(np.isfinite(v).all() for v in (C.data,T.data,a,lo,hi))
        or max_rounds<1 or batch<1):
        raise ValueError("invalid shared surface basis or calibration constraints")
    node=(C@T.multiply(a[:,None])).tocsr()
    upper=node.maximum(0).sum(1).A1>hi
    lower=node.minimum(0).sum(1).A1<lo
    G=sparse.vstack((node[upper],-node[lower]),format='csr');b=np.r_[hi[upper],-lo[lower]]
    gain=np.asarray(T.T@a).ravel()
    x=np.ones(T.shape[1]);active=np.zeros(len(b),bool)
    for it in range(max_rounds+1):
        err=G@x-b
        bad=np.flatnonzero(err>1e-6)
        if not len(bad):break
        if it==max_rounds:raise RuntimeError("surface LP did not converge")
        # Ramp batch size; every added row represents a genuine constraint.
        unseen=bad[~active[bad]]
        if not len(unseen):raise RuntimeError("active linear budget violated numerically")
        n=min(len(unseen),batch*(1+it//4));keep=unseen[np.argpartition(err[unseen],-n)[-n:]]
        active[keep]=True
        res=linprog(-gain,A_ub=G[active],b_ub=b[active],bounds=(0,1),method='highs')
        if not res.success:raise RuntimeError(res.message)
        x=res.x
    d=a*np.asarray(T@x).ravel()
    v=C@d;err=max((v-hi).max(initial=0),(lo-v).max(initial=0))
    if err>1e-6:raise RuntimeError("unverified surface budget")
    return d,dict(converged=True,pre_quantization_error=float(err),nodes=len(x),rounds=it,
                  active_constraints=int(active.sum()),retained_l1=float(d.sum()))
