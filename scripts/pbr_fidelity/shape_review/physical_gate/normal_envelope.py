"""Partial pigment proposals under two physically rendered normal fields.
The certificate is for their common RADIANCE segment, not arbitrary normal
interpolation: validate against a separately rendered physical intermediate."""
import numpy as np
from .measure import linear

def evidence(parent,offer,photo,margin=3.0):
    p,q,g=map(lambda x:np.asarray(x,dtype='d'),(parent,offer,photo))
    if (p.ndim!=4 or p.shape!=q.shape or p.shape[1:]!=(2,2,3) or g.shape!=(len(p),2,3)
            or not all(np.isfinite(v).all() for v in (p,q,g)) or ((g<0)|(g>255)).any()
            or not np.isfinite(margin) or margin<=0):
        raise ValueError('require registered P/Q, two real views and two physical normals')
    ref=linear(g);step=(linear(np.minimum(255,g+1))-linear(np.maximum(0,g-1)))/2
    P=(p-ref[:,:,None])/step[:,:,None];Q=(q-ref[:,:,None])/step[:,:,None]
    u,v=P[:,:,0],Q[:,:,0];du=P[:,:,1]-u;dv=Q[:,:,1]-v
    a=np.mean(du*du-dv*dv,2);b=2*np.mean(u*du-v*dv,2);c=np.mean(u*u-v*v,2)
    s=np.clip(np.divide(-b,2*a,out=np.zeros_like(a),where=a>0),0,1)
    worst=np.minimum(np.minimum(c,a+b+c),np.where(a>0,(a*s+b)*s+c,np.inf))
    norm=lambda z:np.sqrt(np.mean(z*z,-1))
    # Convexity bounds the denominator at the extrema of each norm.
    bound=norm(P).max(2)+norm(Q).max(2)
    good=(g>1).all((1,2))&(g<254).all((1,2))
    nominal=good&((norm(u)-norm(v))>margin).all(1)
    robust=good&(worst>margin*bound).all(1)
    return dict(nominal=nominal,robust=robust,lowerBound=np.divide(worst,bound,out=np.zeros_like(worst),where=bound>0))
