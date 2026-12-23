"""Fit signed detail observations to a shared UV atlas's bilinear samples.
Rows must come from verified raster hits. Does not mix chart pixels by distance."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr


def fit(rows, interpolation, targets, confidence, count, *, damp=.16, passes=3):
    r=np.asarray(rows); w=np.asarray(interpolation); y=np.asarray(targets); c=np.asarray(confidence)
    if (r.ndim!=2 or r.shape[1]!=4 or w.shape!=r.shape or r.dtype.kind not in 'iu'
            or (r<0).any() or (r>=count).any() or y.shape!=(len(r),) or c.shape!=y.shape
            or count<0 or damp<=0 or passes<1 or (w<0).any() or (c<0).any()
            or not all(np.isfinite(v).all() for v in (w,y,c)) or not np.allclose(w.sum(1),1.,atol=2e-6)):
        raise ValueError("invalid bilinear observation")
    H=sparse.csr_matrix((w.ravel(),(np.repeat(np.arange(len(r)),4),r.ravel())),shape=(len(r),count))
    d=np.zeros(count)
    if not len(r) or not np.any(c):return d
    for it in range(passes):
        weights=c if it==0 else c*np.minimum(1.,9/np.maximum(1.,abs(y-H@d)))
        weighted=H.multiply(np.sqrt(weights)[:,None]).tocsr()
        d=lsqr(weighted,y*np.sqrt(weights),damp=damp,atol=2e-5,btol=2e-5,iter_lim=65)[0]
    return d
