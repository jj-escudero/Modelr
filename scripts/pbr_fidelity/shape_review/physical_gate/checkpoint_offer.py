"""Rebase *proposals*, never published atlas bytes, onto exact shared material.

Conservatively leave conflicting neighborhoods on the checkpoint untouched.
This only protects the texture itself; optical spill and shading differences
still need a reimported render against the checkpoint, not the native parent.
"""
import numpy as np
from scipy import ndimage as nd


def on_shared_material(base, finish, ancestor, ancestor_finish, proposal):
    arms=[np.asarray(z) for z in (base,finish,ancestor,ancestor_finish,proposal)]
    if (any(z.dtype!=np.uint8 or z.shape!=arms[0].shape for z in arms) or
            arms[0].ndim!=3 or arms[0].shape[2]!=3):
        raise ValueError('need five aligned opaque RGB8 textures')
    conflict=np.any(base!=ancestor,axis=2)|np.any(finish!=ancestor_finish,axis=2)
    # A bilinear footprint spans adjacent texels; wrapping at a chart boundary
    # must not leave the opposite atlas border unprotected.
    fixed=nd.maximum_filter(conflict,size=3,mode='wrap')
    return np.where(fixed[...,None],base,proposal),fixed
