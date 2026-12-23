"""Experimental winner among existing atlas proposals, one decision per surface
node. Strata from a camera are repeatability checks, not independent views."""
import numpy as np
def choose(mass,wins,losses,net,intrinsic,*,minimum_mass=4.):
    """Arrays [camera,offer,split,node]. win/loss are WEIGHTED COUNTS;
    net and intrinsic are weighted sums of error reduction, in display levels."""
    m,w,l,n,a=[np.asarray(z,float) for z in (mass,wins,losses,net,intrinsic)]
    if (m.ndim!=4 or m.shape[2]!=2 or not all(z.shape==m.shape and np.isfinite(z).all() for z in (m,w,l,n,a))
        or (m<0).any() or (w<0).any() or (l<0).any() or (w+l>m+1e-6).any() or minimum_mass<=0): raise ValueError("invalid split evidence")
    have=m>=minimum_mass
    # Ties count toward coverage but are not votes for a candidate.
    frac=(w-l)/np.maximum(m,1e-9);gain=n/np.maximum(m,1e-9);alb=a/np.maximum(m,1e-9)
    veto=(have & ((frac<-.08)|(gain<-.35)|(alb<-.25))).any(axis=(0,2))
    support=(have & (frac>.04) & (gain>.35)).all(axis=2)
    eligible=support.any(axis=0)&~veto
    covered=have.all(axis=2)
    merit=(np.where(covered,frac.min(axis=2),0).sum(axis=0)/covered.sum(axis=0).clip(1))
    score=np.where(eligible,merit,-np.inf)
    winner=score.argmax(axis=0); weights=np.eye(m.shape[1])[winner]*eligible.any(axis=0)[:,None]
    return weights,{'veto':veto,'support_count':support.sum(axis=0),'fraction_balance':merit}
