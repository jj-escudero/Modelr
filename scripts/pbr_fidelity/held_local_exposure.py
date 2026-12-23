"""Experimental nuisance-light control for comparing PBR renders. A smooth,
achromatic multiplier is inferred from OTHER spatial tiles of the parent vs
guide; it is frozen for every proposal. Never produces an albedo edit."""
import numpy as np
from scipy import ndimage as nd
def illumination(parent,guide,valid,*,sigma=24.,tile=12,limit=1.67):
    p,g=np.asarray(parent),np.asarray(guide);m=np.asarray(valid,bool)
    if p.shape!=g.shape or p.shape!=(*m.shape,3) or m.ndim!=2 or tile<1 or sigma<=0 or limit<1 or not np.isfinite(p[m]).all() or not np.isfinite(g[m]).all():raise ValueError("invalid registered radiance")
    # Reject black/white clipping in either image. Fit log exposure only, not
    # a color transform. Equalize R/G/B via one factor shared by all channels.
    py=p.mean(2);gy=g.mean(2);a=m&(py>.012)&(gy>.012)&(py<.92)&(gy<.92)
    ratio=np.log(np.maximum(gy,.001)/np.maximum(py,.001)).clip(-np.log(limit),np.log(limit))
    y,x=np.indices(m.shape);split=(y//tile+x//tile)%2;factor=np.ones_like(py,dtype=float);support=np.zeros_like(m)
    for i in (0,1):
        train=(split!=i)&a;z=nd.gaussian_filter(train.astype(float),sigma,mode='constant');total=nd.gaussian_filter(np.where(train,ratio,0.),sigma,mode='constant')
        test=(split==i)&m&(z>.10);factor[test]=np.exp(total[test]/z[test]);support|=test
    return factor,support
