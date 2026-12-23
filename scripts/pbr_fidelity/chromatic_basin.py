"""Experimental broad pigment cue. A large-scale intensity residual may
extend a narrow trough cue only if it persists in the unlit pigment and
there is an independent chromatic boundary on the dark side. This produces
a *hint*, not permission to change the UV atlas. No landmarks or reserve."""
import numpy as np
from scipy import ndimage as nd
from dark_mark_response import dark_mark_residual, trough


def _chroma_departure(img, sigma):
    # Normalized RGB is invariant to scalar shading in these input units.
    # Do not let near-black noise purport to identify pigment.
    mean=img.mean(2)
    ch=img/np.maximum(mean,1e-5)[...,None]
    avg=nd.gaussian_filter(ch,(sigma,sigma,0))
    return np.max(abs(ch-avg),axis=2)*np.clip((mean-8)/16,0,1)


def residual(lit, guide, pigment, visible):
    lit,guide,pigment=[np.asarray(z,'f') for z in (lit,guide,pigment)]
    m=np.asarray(visible)
    if (m.dtype!=bool or m.ndim!=2 or lit.shape!=(*m.shape,3) or
        lit.shape!=guide.shape or lit.shape!=pigment.shape or
        not all(np.isfinite(a[m]).all() for a in (lit,guide,pigment))):
        raise ValueError("expected registered RGB and geometric visibility")
    if not m.any():return np.zeros(m.shape,'f'),np.zeros(m.shape,bool)
    nn=tuple(nd.distance_transform_edt(~m,return_distances=False,return_indices=True))
    a,g,p=[z[nn] for z in (lit,guide,pigment)]
    y,ref,alb=[z.mean(2) for z in (a,g,p)]
    small=dark_mark_residual(y,ref,m)
    base=small.copy(); dist=nd.distance_transform_edt(m)
    chromag=_chroma_departure(g,24)
    chromap=_chroma_departure(p,24)
    curves=[[trough(x,s) for s in (35,71,141)] for x in (ref,y,alb)]
    for j in (0,1):
        d=[curves[k][j+i]-curves[0][j+i] for k in (1,2) for i in (0,1)]
        sign=np.sign(d[0])
        common=sign*np.maximum(0,np.minimum.reduce([sign*t for t in d]))
        # Require a hue/material cue where pigment would be added or removed.
        # A broad achromatic shadow alone cannot generate an extension.
        chroma=np.where(common<0,chromag,chromap)
        trust=np.clip((chroma-.045)/.12,0,1)*np.clip((dist-5)/(12+8*j),0,1)
        extra=(abs(common)-abs(base)).clip(0)*trust
        compatible=(base*common>=0)&m
        base=np.where(compatible,base+np.sign(common)*extra,base)
    return np.where(m,base,0),m&(abs(base-small)>1)
