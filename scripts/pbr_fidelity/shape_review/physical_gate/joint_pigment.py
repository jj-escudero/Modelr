"""Find a common RGB displacement, not three independently certified axes.
A direction is used only if a dual lower bound proves *every* feasible
pigment in a two-camera response polytope has positive projection on it.
Photometric model error outside that polytope is a separate empirical test.
"""
import numpy as np
from scipy.optimize import linprog
from .measure import linear

def project(images,offsets,obs,nuisance=None,tolerance=3,roundoff=1.,steps=10):
    c,d,g=map(lambda a:np.asarray(a,'d'),(images,offsets,obs));K=len(c)
    if (K<1 or c.shape!=(K,2,3) or d.shape!=(K,3) or g.shape!=(2,3) or not all(np.isfinite(v).all() for v in (c,d,g))
            or ((g<0)|(g>255)).any() or tolerance<=0 or roundoff<0 or steps<1):
        raise ValueError('bad convex pigment measurements')
    empty=lambda:dict(admitted=False,delta=np.zeros(3),certifiedReduction=0.)
    if np.any((g<=1)|(g>=254)):return empty()
    n=np.empty((2,0,3)) if nuisance is None else np.asarray(nuisance,'d')
    if n.ndim!=3 or n.shape[0]!=2 or n.shape[2]!=3 or not np.isfinite(n).all():raise ValueError('bad lamp responses')
    n=np.concatenate([np.zeros((2,1,3)),n],axis=1);L=n.shape[1];m=K+2*L
    C=np.zeros((6,m));C[:,:K]=c.reshape(K,6).T
    E=np.zeros((3,m+2));E[0,:K]=1;blocks=[slice(0,K)]
    for view in (0,1):
        block=slice(K+view*L,K+(view+1)*L);blocks.append(block)
        C[3*view:3*view+3,block]=n[view].T;E[1+view,block]=1
    low=linear(np.maximum(0,g-tolerance)).ravel();high=linear(np.minimum(255,g+tolerance)).ravel()
    eye=np.repeat(np.eye(2),3,axis=0);A=np.vstack([np.c_[C,-eye*high[:,None]],np.c_[-C,eye*low[:,None]]])
    A/=np.maximum(np.max(abs(A),axis=1,keepdims=True),1e-8)
    def oracle(v):
        objective=np.r_[d@v,np.zeros(2*L+2)]
        for method in ('highs-ds','highs-ipm'):
            sol=linprog(objective,A_ub=A,b_ub=np.zeros(12),A_eq=E,b_eq=np.ones(3),bounds=[(0,None)]*m+[(.65,1.45)]*2,method=method)
            if sol.status==2:return None
            if not sol.success:continue
            w=sol.x
            if (not np.isfinite(w).all() or np.max(A@w)>2e-7 or np.max(abs(E@w-1))>2e-7
                    or w[:m].min() < -2e-7 or w[m:].min()<.65-2e-7 or w[m:].max()>1.45+2e-7):continue
            lam=np.maximum(-sol.ineqlin.marginals,0);lag=objective+A.T@lam
            lower=sum(lag[b].min() for b in blocks)+np.minimum(.65*lag[m:],1.45*lag[m:]).sum()
            if np.isfinite(lower) and lower<=sol.fun+2e-5:
                return w[:K]@d,lower-1e-8*(1+abs(lam).sum())
        return None
    init=oracle(np.zeros(3))
    if init is None:return empty()
    v=init[0];best=np.zeros(3);cert=0.
    for _ in range(steps):
        l=np.linalg.norm(v)
        if l<1e-5:break
        u=v/l;sol=oracle(u)
        if sol is None:break
        point,lower=sol
        # The emitted RGB label may differ by <=1 in each channel. Subtract
        # its worst possible projection BEFORE nominating the displacement.
        safe=max(0.,lower-roundoff*np.abs(u).sum())
        if safe*safe>cert:best=safe*u;cert=safe*safe
        direction=point-v;norm=direction@direction
        if norm<1e-10:break
        step=np.clip(-(v@direction)/norm,0,1)
        if step*np.sqrt(norm)<1e-5:break
        v=v+step*direction
    return dict(admitted=True,delta=best,certifiedReduction=float(cert))
