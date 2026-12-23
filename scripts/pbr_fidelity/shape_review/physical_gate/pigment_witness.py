"""Look for a signed sensor contrast that no convex mixture of the PBR
corner renders for the old pigment can reproduce. Require the SAME contrast
in both cameras, plus a joint forward explanation by the proposed pigment.
The assertion is relative to this finite bracket, not to all physical BRDFs."""
import numpy as np
from .measure import linear, srgb

def separated_pigment(parent, offer, photo, *, chunk=256):
    p,q,g=map(np.asarray,(parent,offer,photo))
    if (p.ndim!=4 or p.shape!=q.shape or p.shape[1:]!=(2,4,3)
            or g.shape!=(len(p),2,3) or chunk<1
            or not all(np.isfinite(v).all() for v in (p,q,g))
            or ((g<0)|(g>255)).any()):raise ValueError('invalid physical measurements')
    # The sign of a linear contrast on a convex hull is certified by its
    # extrema at the vertices. Interval bounds include sensor/renderer error.
    directions=np.array([[1,0,0],[0,1,0],[0,0,1],[1,-1,0],[0,1,-1],[-1,0,1]],'f')
    directions=np.concatenate([directions,-directions])
    h=np.linspace(0,1,9,dtype='f');m,r=np.meshgrid(h,h,indexing='ij')
    weights=np.stack(((1-m)*(1-r),(1-m)*r,m*(1-r),m*r),-1).reshape(81,4)
    permits=np.zeros(len(g),bool);witnesses=np.zeros((len(g),12),bool)
    for i in range(0,len(g),chunk):
        sl=slice(i,i+chunk);obs=g[sl]
        # Clipped measurements constrain only one side. Abstain on them
        # rather than treating clipped white as an exact radiance.
        interior=((obs>7)&(obs<248)).all((1,2))
        low,high=linear(np.maximum(0,obs-7)),linear(np.minimum(255,obs+7))
        floor=low @ directions.clip(0).T + high @ directions.clip(max=0).T
        ceiling=(p[sl] @ directions.T).max(2)
        separated=(floor>ceiling).all(1)&interior[:,None]
        pred=srgb(np.einsum('nvfc,sf->nsvc',q[sl],weights,optimize=True))
        can_explain=(abs(pred-obs[:,None]).max((2,3)).min(1)<=4)
        witnesses[sl]=separated;permits[sl]=separated.any(1)&can_explain
    return permits,witnesses
