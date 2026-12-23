"""Experimental lamp calibration frozen before a proposal is generated. Choose
spatially distributed rays without looking at the photograph or its residual;
reserve all their neighbours' UV taps and verify leakage on actual imports."""
import numpy as np
from scipy import ndimage as nd
from scipy.optimize import nnls
from .measure import actual_taps,linear,srgb
NAMES=('ambiente','frontal','arriba','izquierda','derecha','inferior','contraluz')
def anchors(valid,ray,shape,cell=16):
 if ray.shape!=valid.shape+(4,) or valid.dtype!=bool:raise ValueError('incompatible geometry mask')
 valid=valid&(ray[...,3]>0);interior=nd.distance_transform_edt(valid)>5
 selected=np.zeros_like(valid);h,w=valid.shape
 for y in range(0,h,cell):
  for x in range(0,w,cell):
   ys,xs=np.where(interior[y:y+cell,x:x+cell])
   if not len(xs):continue
   j=np.argmin((ys-(cell-1)/2)**2+(xs-(cell-1)/2)**2);selected[y+ys[j],x+xs[j]]=True
 neighbours=nd.maximum_filter(selected,size=5)&valid
 uv=ray[...,:2][neighbours];ii,ww=actual_taps(uv,shape)
 keep=np.zeros(shape,bool);keep.ravel()[ii[ww>0]]=True
 # Extra UV margin is not presumed correct for every material filter. A
 # rendered strong intervention certifies (or contradicts) the actual rays.
 return selected,nd.maximum_filter(keep,size=5)
def fit(P,g):
 if P.ndim!=3 or P.shape[1:]!=(3,len(NAMES)) or g.shape!=P.shape[:2] or len(P)<50:raise ValueError('insufficient distributed physical anchors')
 P=P.astype(float);A=P.reshape(-1,len(NAMES));t=linear(g);target=t.ravel();w0=np.repeat(t.mean(1).clip(.025)**-.6,3);ww=w0.copy()
 for _ in range(4):
  co=nnls(np.vstack([A*ww[:,None],np.eye(len(NAMES))*.07]),np.r_[target*ww,np.zeros(len(NAMES))])[0]
  err=abs(srgb(P@co)-g).mean(1);ww=w0*np.repeat(np.sqrt(np.minimum(1,14/err.clip(1))),3)
 return co
