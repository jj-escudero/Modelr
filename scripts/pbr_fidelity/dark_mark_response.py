"""Experimental paired dark-mark response for registered luminance views."""
import numpy as np
from scipy import ndimage as nd

def trough(x,s):
    # Closing envelopes the local trough and is invariant to constant exposure.
    y=nd.gaussian_filter(x,1.25)
    return nd.grey_closing(y,size=(s,s))-y

def dark_mark_residual(cur, guide, visible):
    """Signed local pigment evidence, not albedo or an acceptance decision."""
    cur,guide=np.asarray(cur),np.asarray(guide)
    visible=np.asarray(visible,bool)
    if cur.ndim!=2 or cur.shape!=guide.shape or cur.shape!=visible.shape:
        raise ValueError("expected equally sized scalar views and receiver mask")
    if not visible.any(): return np.zeros(cur.shape,dtype=float)
    nn=nd.distance_transform_edt(~visible,return_distances=False,return_indices=True)
    d=[trough(cur[tuple(nn)],s)-trough(guide[tuple(nn)],s) for s in (15,35)]
    return np.where(visible & (d[0]*d[1]>0), np.sign(d[0])*np.minimum(abs(d[0]),abs(d[1])),0)
