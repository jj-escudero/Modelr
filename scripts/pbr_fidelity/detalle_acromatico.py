"""Restrict a proposed local intensity change to a scalar integer offset in RGB8.
Input is an albedo, not a render with lighting. Mixed-sign proposals abstain."""
import numpy as np
def limitar(base,propuesta):
    a,b=np.asarray(base),np.asarray(propuesta)
    if a.dtype!=np.uint8 or b.dtype!=np.uint8 or a.shape!=b.shape or a.ndim<2 or a.shape[-1]!=3:
        raise ValueError('Se requieren dos mapas RGB8 de igual tamaño')
    delta=b.astype(np.int16)-a.astype(np.int16)
    # Closest to the proposal among offsets that do not overshoot any channel.
    step=np.maximum(delta.min(axis=-1),0)+np.minimum(delta.max(axis=-1),0)
    return (a.astype(np.int16)+step[...,None]).astype(np.uint8)
