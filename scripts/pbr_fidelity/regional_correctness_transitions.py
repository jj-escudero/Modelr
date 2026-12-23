"""Experimental: count crossings of a fixed reference tolerance, not mere
reductions in error. A caller supplies registered, comparable residuals, a
tolerance frozen before observing the offer, and a calibration margin.
Occluded samples are excluded from the visible denominator; ambiguous boundary cases cannot vote.
"""
import numpy as np


def classify(before, after, tolerance, uncertainty, visible):
    a,b,t,u=np.broadcast_arrays(*map(lambda x:np.asarray(x,dtype=float),
                                    (before,after,tolerance,uncertainty)))
    m=np.asarray(visible)
    if m.dtype!=bool or m.shape!=a.shape:
        raise ValueError("need a visibility mask for the same observations")
    if any(not np.isfinite(x[m]).all() or (x[m]<0).any() for x in (a,b,t,u)):
        raise ValueError("invalid visible residual or calibration")
    # Accept at the near boundary, reject strictly beyond the far boundary.
    ac,bc=a<=t-u,b<=t-u
    aw,bw=a>t+u,b>t+u
    gain=m&aw&bc;loss=m&ac&bw
    same=m&((ac&bc)|(aw&bw))
    ambiguous=m&~(gain|loss|same)
    return dict(visible=m,wrong_to_right=gain,right_to_wrong=loss,
                stayed_right=m&ac&bc,stayed_wrong=m&aw&bw,ambiguous=ambiguous)
