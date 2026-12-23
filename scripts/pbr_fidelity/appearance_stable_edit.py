"""Experimental atlas-review signal using paired decoder changes at identical
geometry and seed but different valid reconstructions of the same pigment.
Never treat these numerical controls as independent camera/reference votes."""
import numpy as np
def stable_edit(edits,*,control=False):
    a=np.asarray(edits,dtype=float)
    if a.ndim<2 or a.shape[0]<2 or a.shape[-1]!=3 or not np.isfinite(a).all():raise ValueError("need finite paired RGB edits")
    # Define a direction from a REAL proposal, not independent medians in R,G,B.
    # Medoid minimizes total RGB distance across numerical replicas.
    costs=np.stack([np.linalg.norm(a-x,axis=-1).sum(axis=0) for x in a])
    idx=np.lexsort((a[...,2],a[...,1],a[...,0],costs),axis=0)[0]
    v=np.take_along_axis(a,idx[None,...,None],axis=0)[0]
    if control:return v
    mag=np.linalg.norm(v,axis=-1);unit=v/np.maximum(mag[...,None],1e-12)
    projection=(a*unit).sum(axis=-1)
    # A proposal nearly orthogonal to the others does not certify their
    # amplitude. Subtract the perpendicular component as uncertainty.
    off=np.linalg.norm(a-projection[...,None]*unit,axis=-1)
    common=np.maximum(0,(projection-off).min(axis=0))
    return unit*np.minimum(common,mag)[...,None]
