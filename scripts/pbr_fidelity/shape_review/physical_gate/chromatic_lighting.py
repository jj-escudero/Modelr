"""Experimental: estimate incident RGB light powers, never albedo, from
immutable anchor samples. The default calibrator remains achromatic."""
import numpy as np
from scipy.optimize import nnls
from .stationary_calibration import NAMES,fit
from .measure import linear,srgb

def estimate(P,g,shrink=.15):
 if np.shape(P)!=(len(g),3,len(NAMES)) or np.shape(g)!=(len(g),3) or len(g)<50 or not (np.isfinite(P).all() and np.isfinite(g).all() and np.min(P)>=0 and np.min(g)>=0 and np.max(g)<=255):raise ValueError('invalid calibration samples')
 if not np.isfinite(shrink) or shrink<=0:raise ValueError('need positive shared-spectrum regularization')
 neutral=fit(P,g);P=P.astype(float);target=linear(g);base=target.mean(1).clip(.025)**-.6;w=base.copy();eye=np.eye(len(NAMES))*shrink
 for _ in range(4):
  co=np.array([nnls(np.vstack((P[:,j,:]*w[:,None],eye)),np.r_[target[:,j]*w,shrink*neutral])[0] for j in range(3)]).T
  pred=np.einsum('icb,bc->ic',P,co);err=abs(srgb(pred)-g).mean(1);w=base*np.sqrt(np.minimum(1,14/err.clip(1)))
 return co
def light_record(powers):
 p=np.asarray(powers,dtype=float)
 if p.shape!=(len(NAMES),3) or not np.isfinite(p).all() or p.min()<0:raise ValueError('expected nonnegative RGB power for every light')
 energy=p.max(axis=1);colors=np.divide(p,energy[:,None],out=np.ones_like(p),where=energy[:,None]>0)
 return dict(luces=dict(zip(NAMES,energy.tolist())),colorLineal=dict(zip(NAMES,colors.tolist())))

def select_spectrum(P,g,yx):
 """Decide on immutable anchor colors only. A flexible light must improve
 withheld spatial blocks consistently; uncertainty retains a neutral fit.
 This is a lighting decision, never permission to apply a texture."""
 coords=np.asarray(yx)
 if coords.shape!=(len(g),2) or not np.issubdtype(coords.dtype,np.integer) or (coords<0).any() or len(np.unique(coords,axis=0))!=len(coords):raise ValueError('invalid calibration anchor locations')
 # Each group is a disjoint set of 32 px spatial blocks, not independent RGB channels.
 group=(coords[:,0]//32+2*(coords[:,1]//32))%4
 folds=[]
 for i in range(4):
  val=group==i
  if val.sum()<12 or (~val).sum()<50:return 'shared-white',folds
  x,y=P[~val],g[~val];v,t=P[val],g[val]
  a=abs(srgb(v@fit(x,y))-t).mean()
  b=abs(srgb(np.einsum('icb,bc->ic',v,estimate(x,y)))-t).mean()
  folds.append(dict(group=i,anchors=int(val.sum()),shared=float(a),colored=float(b)))
 return ('separable-RGB' if all(f['shared']-f['colored']>.5 for f in folds) else 'shared-white'),folds
