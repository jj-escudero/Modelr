"""Experimental, geometry-registered pigment donor, never standalone approval."""
import numpy as np
from scipy.spatial import cKDTree


def reflect(x,normal,offset):
    x=np.asarray(x,float);u=np.asarray(normal,float)
    if x.shape[-1]!=3 or u.shape!=(3,) or not np.isfinite(u).all() or not np.isclose(u@u,1):
        raise ValueError('expected XYZ and a unit plane normal')
    return x-2*((x@u-offset)[...,None]*u)


def reflection_plane(x,n,mesh_center):
    # Fit geometry only; no pigment or reference images enter this choice.
    x=np.asarray(x,float);n=np.asarray(n,float);c=np.asarray(mesh_center,float)
    if x.ndim!=2 or x.shape!=n.shape or x.shape[1]!=3 or len(x)<32:
        raise ValueError('need aligned oriented surface points')
    tree=cKDTree(np.c_[x,.025*n]);_,vec=np.linalg.eigh(np.cov(x.T));candidates=[]
    for u in list(np.eye(3))+list(vec.T):
        for shift in (-.012,0.,.012):
            o=c@u+shift;p=reflect(x,u,o);rn=reflect(n,u,0)
            d,i=tree.query(np.c_[p,.025*rn]);away=abs(x@u-o)>.025
            good=(np.linalg.norm(x[i]-p,axis=1)<.012)&((rn*n[i]).sum(1)>.85)
            # A spurious plane through most of a thin object must not win on
            # just a few tips: use all input points in the coverage denominator.
            score=(good&away).mean()
            candidates.append((float(score),-float(np.minimum(d,.04).mean()),u.copy(),float(o)))
    return max(candidates,key=lambda v:v[:2])


def justified(target,target_n,donor,donor_n,base,pred,anchors,anchor_n,anchor_error,*,plane,offset):
    """Require independent local material agreement on a separated surface.
    Anchor RGB is never queried at the missing target itself."""
    x=np.asarray(target);z=np.asarray(anchors)
    if (x.ndim!=2 or x.shape[1:]!=(3,) or np.shape(target_n)!=x.shape or
            any(np.shape(a)!=x.shape for a in (donor,donor_n,base,pred)) or
            z.ndim!=2 or z.shape[1:]!=(3,) or np.shape(anchor_n)!=z.shape or
            np.shape(anchor_error)!=(len(z),)):
        raise ValueError('unaligned surface and pigment evidence')
    eligible=np.zeros(len(x),bool)
    if len(z)>=4:
        gap,i=cKDTree(np.c_[z,.035*anchor_n]).query(np.c_[x,.035*target_n],k=4)
        dirs=(anchor_n[i]*target_n[:,None]).sum(2)
        eligible=(gap[:,-1]<.045)&(dirs.min(1)>.80)&(np.asarray(anchor_error)[i].max(1)<=10)
    reflected=reflect(x,plane,offset);rn=reflect(target_n,plane,0.)
    eligible&=(np.linalg.norm(reflected-donor,axis=1)<.01)&((rn*donor_n).sum(1)>.90)
    eligible&=np.linalg.norm(reflected-x,axis=1)>.05
    return np.where(eligible[:,None],pred,base),eligible


def transport(x,n,donor,donor_n,base,pigment,a,an,residual,*,plane,offset):
    """Transport a paint pattern, not its absolute color. Estimate the local
    side-to-side RGB offset on paired *observed* anchors. Two disjoint groups
    of nearest cells must independently agree about that offset."""
    x,n,donor,donor_n,base,pigment,a,an,residual=map(np.asarray,(x,n,donor,donor_n,base,pigment,a,an,residual))
    if (x.ndim!=2 or x.shape[1:]!=(3,) or any(y.shape!=x.shape for y in (n,donor,donor_n,base,pigment))
            or a.ndim!=2 or a.shape[1:]!=(3,) or a.shape!=an.shape or a.shape!=residual.shape
            or not all(np.isfinite(y).all() for y in (x,n,donor,donor_n,base,pigment,a,an,residual))):
        raise ValueError('invalid registered target or observed correspondence')
    pred=base.copy();use=np.zeros(len(x),bool)
    reflected=reflect(x,plane,offset);rn=reflect(n,plane,0.)
    match=(np.linalg.norm(reflected-donor,axis=1)<.01)&((rn*donor_n).sum(1)>.90)&(np.linalg.norm(reflected-x,axis=1)>.05)
    for sign in (-1,1):
        pool=np.flatnonzero((a@plane-offset)*sign>0);ix=np.flatnonzero(match&((x@plane-offset)*sign>0))
        if len(pool)<8 or not len(ix):continue
        tree=cKDTree(np.c_[a[pool],.045*an[pool]])
        gap,i=tree.query(np.c_[x[ix],.045*n[ix]],k=8);i=pool[i]
        rr=residual[i].astype(float);bias=np.median(rr,axis=1)
        parity=abs(np.median(rr[:,::2],axis=1)-np.median(rr[:,1::2],axis=1)).mean(1)
        dev=abs(rr-bias[:,None]).mean(2);coherent=(np.quantile(dev,.75,axis=1)<=10)&(parity<=6)
        accept=(gap[:,-1]<=.09)&((an[i]*n[ix,None]).sum(2).min(1)>.80)&coherent
        chosen=ix[accept];pred[chosen]=np.clip(np.rint(pigment[chosen].astype(float)+bias[accept]),0,255);use[chosen]=True
    return pred,use
