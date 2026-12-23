"""One-band trust rule for a warm-start albedo review, in encoded levels.
Inputs are already filtered and registered. This neither assigns visibility nor
allows a reference to introduce pigment unsupported by the paired proposal.
"""
import numpy as np


def backed_band(response, reconstruction, lit_residual, sensitivity):
    """Retain the shared signed part of a decoder edit, its codec, and the photo."""
    v, c, r, j = (np.asarray(z, dtype=np.float32) for z in
                   (response, reconstruction, lit_residual, sensitivity))
    if not (v.shape == c.shape == r.shape == j.shape):
        raise ValueError("all terms must refer to identical registered rays")
    if not all(np.isfinite(z).all() for z in (v,c,r,j)):
        raise ValueError("nonfinite pigment evidence")
    sign = np.sign(v)
    allowance = np.minimum(np.abs(v), np.minimum(sign*c, sign*r/np.clip(j,.25,2.8)))
    return np.where(j > 0, sign*np.maximum(0,allowance), 0)
