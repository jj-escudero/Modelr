"""Experimental convex mixing of proposed *pigment* in linear-light RGB.
Alphas are shared across channels. The unused simplex weight keeps the parent.
Never applies to normals, masks or packed data textures.
"""
import numpy as np


def mix(parent, offers, weights):
    parent=np.asarray(parent)
    if parent.ndim!=3 or parent.shape[-1]!=3 or parent.dtype!=np.uint8:
        raise ValueError("expected an RGB8 parent atlas")
    if len(offers)!=len(weights) or not len(offers):
        raise ValueError("one weight per offer required")
    total=np.zeros(parent.shape[:2],dtype=np.float32)
    ww=[]
    for a,w in zip(offers,weights):
        a=np.asarray(a);w=np.asarray(w,dtype=np.float32)
        if (a.shape!=parent.shape or a.dtype!=np.uint8 or w.shape not in ((),total.shape)
                or not np.isfinite(w).all() or np.any(w<0)):
            raise ValueError("invalid registered offer or weight")
        total+=w;ww.append(w)
    if np.any(total>1+1e-6):raise ValueError("negative parent weight")
    x=np.arange(256,dtype=np.float32)/255
    lut=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
    out=parent.copy()
    # Row chunks bound allocator pressure on full-resolution atlases.
    for y in range(0,len(out),64):
        sl=slice(y,y+64);p=lut[parent[sl]];v=p.copy()
        for a,w in zip(offers,ww):
            alpha=w if w.ndim==0 else w[sl,:,None]
            v+=alpha*(lut[np.asarray(a)[sl]]-p)
        v=np.clip(v,0,1)
        out[sl]=np.rint(255*np.where(v<=.0031308,12.92*v,1.055*v**(1/2.4)-.055)).astype('B')
    return out
