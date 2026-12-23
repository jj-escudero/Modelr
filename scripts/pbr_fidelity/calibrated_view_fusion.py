"""Per-ray confidence for fitting locally decoded detail to an existing UV atlas.
Inputs are already visibility-tested. Functions assign weights, not pixel RGB."""
import numpy as np


def incidence(normals, projection_axes):
    """Absolute normal/view cosine for an orthographic calibration in mesh space."""
    n=np.asarray(normals,dtype=np.float64);axes=np.asarray(projection_axes,dtype=np.float64)
    if n.shape[-1:]!=(3,) or axes.shape!=(2,3) or not np.isfinite(axes).all():
        raise ValueError("expected mesh-space normals and two projection axes")
    direction=np.cross(axes[0],axes[1]);norm=np.linalg.norm(direction)
    if norm<1e-10:raise ValueError("degenerate projection")
    lengths=np.linalg.norm(n,axis=-1)
    return np.divide(abs(n@(direction/norm)),lengths,out=np.zeros_like(lengths),
                     where=np.isfinite(lengths)&(lengths>1e-10)).clip(0,1)


def confidence(before_error, after_error, cosine):
    """Weight improves when decoder structure moves toward registered detail."""
    a,b,c=np.broadcast_arrays(before_error,after_error,cosine)
    if not all(np.isfinite(v).all() for v in (a,b,c)) or (a<0).any() or (b<0).any():
        raise ValueError("nonfinite confidence or negative error")
    improvement=np.clip((a-b)/np.maximum(3.,a),0.,1.)
    return (.015+improvement**2)*np.clip(c,0.,1.)**2


def relative_weights(rows, interpolation, score):
    """Reduce a ray's influence only when competing rays see the same texels."""
    rows=np.asarray(rows);w=np.asarray(interpolation);s=np.asarray(score)
    if rows.ndim!=2 or w.shape!=rows.shape or s.shape!=(len(rows),) or rows.dtype.kind not in 'iu':
        raise ValueError("incompatible ray data")
    if (rows<0).any() or not (np.isfinite(w).all() and np.isfinite(s).all()) or (w<0).any() or (s<0).any() or not np.allclose(w.sum(1),1.,atol=2e-6):
        raise ValueError("invalid rows, interpolation or scores")
    if not len(rows):return s.copy()
    # Caller supplies densely reindexed occupied texels, not a feature/category id.
    best=np.zeros(int(rows.max())+1)
    for i in range(w.shape[1]):
        active=w[:,i]>.05
        np.maximum.at(best,rows[active,i],s[active])
    denominator=np.maximum(s,(best[rows]*w).sum(1)).clip(.0001)
    return s*(s/denominator)**2
