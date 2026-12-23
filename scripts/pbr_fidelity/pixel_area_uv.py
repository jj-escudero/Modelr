"""Small-screen-footprint quadrature on a continuous UV chart. Coordinates
are in texels, derivatives are per screen pixel. Never interpolate across
an occlusion, chart break or unknown projection (caller's visibility gate).
This models first-order texture filtering, not path tracing or occlusion.
"""
import numpy as np


def texel_centers(uv, shape):
    """Unclamped array coordinate for normalized (u, row-v) on an H×W image.
    Clamp only when sampling: the footprint of a border ray may extend inside.
    """
    uv = np.asarray(uv)
    if (uv.shape[-1:] != (2,) or len(shape) != 2 or min(shape) < 1
            or not np.isfinite(uv).all()):
        raise ValueError("invalid texture coordinates")
    height, width = shape
    return uv * np.array([width, height]) - .5


def taps(xy, du, dv, shape, *, width=1.5, samples=4):
    xy,du,dv=map(lambda a:np.asarray(a,float),(xy,du,dv))
    if (xy.ndim!=2 or xy.shape[1]!=2 or xy.shape!=du.shape or xy.shape!=dv.shape or
        len(shape)!=2 or min(shape)<1 or not np.isfinite(width) or not 0<width<=2 or
        not isinstance(samples,int) or not 1<=samples<=8 or
        not np.isfinite([xy,du,dv]).all()):
        raise ValueError("invalid continuous pixel footprint")
    h,w=shape
    phase=(np.arange(samples)+.5)/samples
    # Separable Blackman-Harris quadrature, normalized also for a single tap.
    win=.35875-.48829*np.cos(2*np.pi*phase)+.14128*np.cos(4*np.pi*phase)-.01168*np.cos(6*np.pi*phase)
    win/=win.sum()
    for i,dx in enumerate((phase-.5)*width):
        for j,dy in enumerate((phase-.5)*width):
            z=np.clip(xy+du*dx+dv*dy,[0,0],[w-1,h-1])
            ix,iy=z.astype(int).T
            fx,fy=(z-z.astype(int)).T
            ii=np.stack([(iy+b).clip(0,h-1)*w+(ix+a).clip(0,w-1)
                         for b,a in ((0,0),(0,1),(1,0),(1,1))],axis=1)
            weights=np.stack([(1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy],axis=1)
            yield ii,weights*(win[i]*win[j])
