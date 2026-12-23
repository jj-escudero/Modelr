"""Experimental local shape evidence. For each visible receiver compare the
order of lightness at several scales and directions, using only informative
reference pairs. Adjacent pair tests aren't independent camera votes."""
import numpy as np
from scipy import ndimage as nd

def votes(guide,parent,trial,visible,*,explain=False):
    a,p,b=[np.asarray(z,dtype='f') for z in (guide,parent,trial)]
    m=np.asarray(visible)
    if a.ndim!=2 or p.shape!=a.shape or b.shape!=a.shape or m.shape!=a.shape or m.dtype!=bool or any(not np.isfinite(z).all() for z in (a,p,b)):raise ValueError('incompatible registered images')
    a,p,b=[nd.gaussian_filter(z,.8) for z in (a,p,b)]
    reach=nd.distance_transform_edt(np.pad(m,1))[1:-1,1:-1]
    mass=np.zeros(a.shape,'i');win=mass.copy();loss=mass.copy()
    if explain: exclusive=mass.copy();other=mass.copy();joint=mass.copy();either=mass.copy()
    for r in (3,9,18):
        for dy,dx in ((r,0),(-r,0),(0,r),(0,-r),(r,r),(-r,r),(r,-r),(-r,-r)):
            def diff(z):return z-np.roll(z,(dy,dx),(0,1))
            g=diff(a);valid=(reach>np.hypot(dy,dx)+2)&(abs(g)>4)
            # Tiny differences or a flat candidate do not establish the order.
            ref=np.sign(g);u=diff(p)*ref;v=diff(b)*ref
            mass+=valid;win+=valid&(u<=1)&(v>=2);loss+=valid&(u>=2)&(v<=1)
            if explain:
                gained=valid&(u<=1)&(v>=2)
                center_only=(b-np.roll(p,(dy,dx),(0,1)))*ref>=2
                other_only=(p-np.roll(b,(dy,dx),(0,1)))*ref>=2
                exclusive+=gained&center_only&~other_only
                other+=gained&other_only&~center_only
                joint+=gained&~center_only&~other_only
                either+=gained&center_only&other_only
    if explain:return mass,win,loss,exclusive,other,joint,either
    return mass,win,loss
