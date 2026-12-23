"""Exposure-invariant inputs for the experimental intrinsic material proposer."""
import numpy as np
from .inverse_paint_features import features

def exposure_free(parent_albedo,parent_linear,observed_linear):
    """Quotient out a positive scalar independently per camera and observation
    BEFORE fitting. Cannot identify neutral brightness from that quotient.
    Return visibility mask separately; an invalid receiver must keep its parent.
    """
    p,b,o=[np.asarray(v,'d') for v in (parent_albedo,parent_linear,observed_linear)]
    if not (p.ndim==3 and p.shape[1:]==(2,3) and b.shape==p.shape==o.shape
            and all(np.isfinite(v).all() for v in (p,b,o))):
        raise ValueError('require registered N x 2 x 3 linear appearance')
    valid=np.ones(len(p),bool)
    def chroma(v):
        nonlocal valid
        valid&=(v>=0).all((1,2))&(v<=1).all((1,2))&(v.sum(2)>.009).all(1)
        u=np.maximum(v,0);mass=u.sum(2,keepdims=True)
        return 255*np.divide(u,mass,out=np.zeros_like(u),where=mass>0)
    bc,oc=chroma(b),chroma(o)
    # Exact scale-only perturbations give zero change, independently of any
    # learner or output threshold. Near-black/saturated inputs cannot vote.
    moved=abs(bc-oc).max((1,2))>1.e-4
    return features(p,bc,oc),valid&moved
