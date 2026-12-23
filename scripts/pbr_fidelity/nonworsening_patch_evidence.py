"""Experimental score of a candidate patch, in fixed display units.
Either error (RGB or chromatic) may justify the move; the other need not
improve, but cannot worsen beyond a frozen half-level rounding margin.
The SAME channel of evidence must improve in intrinsic and lit assessments."""
import numpy as np


def score(intrinsic, rendered, *, margin=.5):
    u,v=np.asarray(intrinsic),np.asarray(rendered)
    if u.shape!=v.shape or u.ndim<1 or u.shape[0]!=2 or not (np.isfinite(u).all() and np.isfinite(v).all() and np.isfinite(margin) and margin>=0):raise ValueError('invalid signed gains')
    joint=np.minimum(u,v);return np.where(joint.min(0)>=-margin,joint.max(0),joint.min(0))
