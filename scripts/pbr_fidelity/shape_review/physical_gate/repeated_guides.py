"""Diagnostic 2x2 intervention in optional reference photographs, not a quality gate.

Keep the six-guide parent where the extra views had a reproducible signed effect.
Offer to remove only its excess over the other seed. Compare color codes *within*
each seed before intersecting, never average absolute colors across seeds.
"""
import numpy as np


def residual_offer(four, six, other_four, other_six):
    arms = [np.asarray(im) for im in (four, six, other_four, other_six)]
    if (any(im.shape != arms[0].shape or im.dtype != np.uint8 for im in arms)
            or arms[0].ndim < 1 or arms[0].shape[-1] != 3):
        raise ValueError("need four aligned RGB8 arms")
    a,b,c,d = [v.astype(np.int16) for v in arms]
    x,y = b-a,d-c
    common = np.where(np.sign(x)==np.sign(y), np.sign(x)*np.minimum(abs(x),abs(y)),0)
    # a+common is within [a,b] channelwise, including clipped channels.
    return (a+common).astype(np.uint8)


def visibility_class(required, optional):
    """Classify genuinely visible same-surface receivers, not neural image tiles."""
    p,q = np.asarray(required),np.asarray(optional)
    if (p.ndim!=2 or q.ndim!=2 or p.shape[1]!=q.shape[1] or
            min(len(p),len(q))<1 or p.dtype!=bool or q.dtype!=bool):
        raise ValueError("expected separate camera-by-receiver visibility masks")
    return p.any(0).astype(np.uint8)+2*q.any(0).astype(np.uint8)
