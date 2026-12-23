"""Experimental reference-aligned contour comparison at several contrast
levels in a registered view. No object labels, landmarks or UV coordinates."""
import numpy as np
from scipy import ndimage as nd

def contour_errors(reference,images,visible,*,radius=9):
    g=np.asarray(reference,float); ims=[np.asarray(z,float) for z in images];m=np.asarray(visible,bool)
    if g.ndim!=2 or g.shape!=m.shape or radius<=0 or any(z.shape!=g.shape for z in ims):raise ValueError("invalid registered views")
    costs=[np.zeros_like(g) for _ in ims]
    if not m.any():return costs
    if not all(np.isfinite(z[m]).all() for z in [g,*ims]):raise ValueError("invalid registered luminance")
    # Fill background with receiver samples before finding band contrast;
    # outside the valid receiver neither mismatches nor boundaries cast votes.
    nn=tuple(nd.distance_transform_edt(~m,return_distances=False,return_indices=True))
    def band(z):
        a=z[nn];return nd.gaussian_filter(a,2)-nd.gaussian_filter(a,13)
    b=band(g);bs=[band(z) for z in ims]
    def distance(mark):
        return np.minimum(radius,nd.distance_transform_edt(~mark)) if mark.any() else np.full(g.shape,radius)
    for sign in (-1,1):
        field=sign*b;levels=np.maximum([4.,7.,10.],np.percentile(field[m],[70,82,92]))
        for t in levels:
            ref=m&(field>=t);dr=distance(ref)
            for e,z in zip(costs,bs):
                cur=m&(sign*z>=t)
                # Penalize missing structure at its reference location and
                # hallucinated structure at the actual candidate location.
                e+=np.where(ref&~cur,distance(cur),0)+np.where(cur&~ref,dr,0)
    return [np.where(m,e/6,0) for e in costs]
