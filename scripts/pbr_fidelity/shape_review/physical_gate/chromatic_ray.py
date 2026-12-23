"""Partial, not exact, pigment fixes: brightness-independent color ratios.
A pigment may be nominated only if an observed ratio lies beyond ALL old
finishes in BOTH views; every violated ratio must improve without overshoot.
No photos are converted into new texture values. Does NOT certify brightness."""
import numpy as np
from .measure import linear

def ray_descent(parent,offer,photo):
    p,q,g=map(np.asarray,(parent,offer,photo))
    if (p.ndim!=4 or p.shape!=q.shape or p.shape[1:]!=(2,4,3) or g.shape!=(len(p),2,3)
            or not all(np.isfinite(v).all() for v in (p,q,g)) or ((g<0)|(g>255)).any()):
        raise ValueError('bad color ray')
    interior=((g>7)&(g<248)).all((1,2))
    obslo=linear(np.maximum(0,g-7));obshi=linear(np.minimum(255,g+7))
    separated=np.zeros((len(p),2,6),bool);moves=np.zeros_like(separated)
    # Ratios of positive convex radiances are bounded by their corner
    # ratios. For Q/P ratio change, certify all mixtures (not only corners)
    # by the symmetric coefficients of a second degree polynomial.
    for k,(a,b) in enumerate(((0,1),(1,0),(1,2),(2,1),(2,0),(0,2))):
        floor=obslo[:,:,a]/np.maximum(obshi[:,:,b],1e-12)
        denom=(p[:,:,:,b].min(2)>1e-6)&(q[:,:,:,b].min(2)>1e-6)
        separated[:,:,k]=denom & (p[:,:,:,a]<floor[:,:,None]*p[:,:,:,b]).all(2)
        # Require at least 3% change in ratio, in the nominated direction.
        # E.g. uniform exposure scaling cannot qualify as a hue improvement.
        coeff=q[:,:,:,a,None]*p[:,:,None,:,b]-1.03*p[:,:,:,a,None]*q[:,:,None,:,b]
        ok=((coeff+coeff.swapaxes(2,3))>0).all((2,3))
        no_over=(q[:,:,:,a]<=floor[:,:,None]*q[:,:,:,b]).all(2)
        # An offer that actually enters the sensor error box is also safe:
        # only forbid overshoot above its upper bound.
        high=obshi[:,:,a]/np.maximum(obslo[:,:,b],1e-12)
        bounded=(q[:,:,:,a]<=high[:,:,None]*q[:,:,:,b]).all(2)
        moves[:,:,k]=ok&(no_over|bounded)
    valid=interior & separated.all(1).any(1)
    permit=valid & (~separated|moves).all((1,2))
    return permit,valid[:,None]
