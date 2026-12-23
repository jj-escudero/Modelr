"""Partial identification of pigment from measured PBR probes in two cameras.
A single mixture over actual 3-D material interventions explains *both* images,
but their incident exposure scalars may be different. A channel can be edited
only if *all feasible mixtures* require its sign. This is a certificate for
the finite convex model, NOT a proof about arbitrary real BRDFs or lighting.
"""
import numpy as np
from scipy.optimize import linprog
from .measure import linear

def bounds(images,offsets,observed,tolerance=3,exposure=(.65,1.45)):
    c,d,g=map(lambda a:np.asarray(a,'d'),(images,offsets,observed))
    if (c.ndim!=3 or c.shape[1:]!=(2,3) or d.shape!=(len(c),3) or g.shape!=(2,3)
            or not len(c) or not all(np.isfinite(v).all() for v in (c,d,g))
            or (g<0).any() or (g>255).any() or tolerance<=0 or not 0<exposure[0]<=1<=exposure[1]):
        raise ValueError('bad paired material observations')
    # No finite upper bound on untonemapped intensity from a clipped sensor.
    if np.any((g<=1)|(g>=254)):return None
    low=linear(np.maximum(0,g-tolerance)).ravel();high=linear(np.minimum(255,g+tolerance)).ravel()
    K=len(c);C=c.reshape(K,6).T;eye=np.repeat(np.eye(2),3,axis=0)
    A=np.vstack([np.c_[C,-eye*high[:,None]],np.c_[-C,eye*low[:,None]]])
    E=np.r_[np.ones(K),0,0][None];B=[(0,None)]*K+[exposure]*2
    # Scale each sample constraint. HiGHS may report "unknown" on a
    # near-degenerate row; it is not evidence that no pigment is feasible.
    A=A/np.maximum(np.max(abs(A),axis=1,keepdims=True),1.e-8)
    limits=[]
    for col in d.T:
        objective=np.r_[col,0,0];pair=[]
        for sign in (1,-1):
            # A feasible primal witness AND a conservative dual-side bound
            # are required. Do not equate the primal optimum with a certified
            # lower bound (numerically it can err in the unsafe direction).
            dual=None
            for method in ('highs-ds','highs-ipm'):
                res=linprog(sign*objective,A_ub=A,b_ub=np.zeros(12),A_eq=E,b_eq=[1.],bounds=B,method=method)
                if res.status==2:return None
                if not res.success:continue
                xx=res.x
                if (not np.isfinite(xx).all() or np.max(A@xx)>2e-7 or abs(xx[:K].sum()-1)>2e-7
                        or xx[:K].min() < -2e-7 or xx[K:].min()<exposure[0]-2e-7 or xx[K:].max()>exposure[1]+2e-7):
                    continue
                lam=np.maximum(-np.asarray(res.ineqlin.marginals),0)
                lag=sign*objective+A.T@lam
                # inf over simplex weights and two scalar exposures, with
                # each inequality multiplier nonnegative: valid for ANY
                # inequality multipliers, not just perfect solver duals.
                value=lag[:K].min()+np.minimum(exposure[0]*lag[K:],exposure[1]*lag[K:]).sum()
                if not np.isfinite(value) or value>res.fun+2e-6:continue
                dual=value-1.e-8*(1+np.sum(abs(lam)));break
            if dual is None:return None
            pair.append(sign*dual)
        if pair[0]>pair[1]+1.e-6:return None
        limits.append(pair)
    return np.array(limits)

def conservative(interval,roundoff=1.):
    if interval is None:return np.zeros(3)
    v=np.asarray(interval,'d')
    if v.shape!=(3,2) or not np.isfinite(v).all() or np.any(v[:,0]>v[:,1]+1e-5) or roundoff<0:raise ValueError('invalid color interval')
    return np.maximum(v[:,0]-roundoff,0)+np.minimum(v[:,1]+roundoff,0)
