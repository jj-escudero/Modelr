"""Fit shared linear albedo across measured camera responses for one fixed
finish. Every camera must see the same surface, verified by CALLER. Invert
two secants of an actual rendered BRDF chart; no reference RGB is an albedo.
Only diagnoses observability. Never publishes a material."""
import numpy as np
from .measure import linear,srgb
LEVELS=linear(np.array([0.,128.,255.]))
def invert(curves,photos):
 c=np.asarray(curves,dtype='d');g=np.asarray(photos,dtype='d')
 if c.ndim!=4 or c.shape[1]<2 or c.shape[-2:]!=(3,3) or g.shape!=c.shape[:2]+(3,) or not np.isfinite(c).all() or not np.isfinite(g).all() or g.min()<0 or g.max()>255:raise ValueError('invalid multi-camera observations')
 target=linear(g);weight=np.maximum(target,.01)**(-.58)
 # Exact weighted LS on each segment for each independent color channel.
 params=[];errors=[]
 for j in (0,1):
  a=c[:,:,j];b=c[:,:,j+1]-a
  denom=np.sum((weight*b)**2,axis=1)
  t=np.divide(np.sum((weight**2)*b*(target-a),axis=1),denom,out=np.zeros_like(denom),where=denom>1e-14).clip(0,1)
  params.append(LEVELS[j]+t*(LEVELS[j+1]-LEVELS[j]))
  errors.append(np.sum((weight*(a+b*t[:,None]-target))**2,axis=1))
 seg=errors[1]<errors[0];albedo=np.where(seg,params[1],params[0]);pred=forward(c,albedo)
 residual=abs(srgb(pred)-g)
 # Uninformative/strongly nonmonotone response and clipped photo are vetoes.
 # Don't ratify a finish based solely on a white highlight or black silhouette.
 usable=(~(g>=254).any((1,2)))&(np.diff(c,axis=2).min((1,2,3))>=-.005)&((srgb(c[:,:,2])-srgb(c[:,:,0])).min((1,2))>12)
 return albedo,residual.mean((1,2)),usable
def forward(c,albedo):
 a=np.asarray(albedo);seg=a>LEVELS[1];t0=a/LEVELS[1];t1=(a-LEVELS[1])/(1-LEVELS[1])
 return np.where(seg[:,None],c[:,:,1]+(c[:,:,2]-c[:,:,1])*t1[:,None],c[:,:,0]+(c[:,:,1]-c[:,:,0])*t0[:,None])
