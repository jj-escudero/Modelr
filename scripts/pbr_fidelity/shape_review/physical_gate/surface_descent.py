"""Look for signed subthreshold progress at the *same native UV receiver* in
two true cameras. This is a trajectory proposal, never standalone approval."""
import numpy as np
from scipy import ndimage as nd
from .measure import srgb,actual_taps
def signs(p,q,photo,visible,n):
 if not np.array_equal(p[...,3],q[...,3]):raise ValueError('silhouette changed')
 ok=nd.distance_transform_edt(visible&(p[...,3]>.99))>5*n/512
 P,Q=[srgb(x[...,:3]) for x in (p,q)];v=Q-P
 err0,err1=[abs(im-photo).mean(2) for im in (P,Q)]
 win=7 if n==512 else 11
 hp=lambda im:im-nd.uniform_filter(im,(win,win,1),mode='nearest')
 g=hp(photo);detail=abs(hp(Q)-g).mean(2)-abs(hp(P)-g).mean(2)
 if not np.isfinite(err1[ok]).all() or not np.isfinite(detail[ok]).all():raise ValueError('invalid physical measurements')
 return ok&(err0>22)&(err0-err1>=3)&(detail<=1),ok&((err1-err0>3)|(detail>3)|((err0<=18)&(err1>22)))
def owner(ray,face):
 ii,ww=actual_taps(ray[...,:2].reshape(-1,2),face.shape)
 owners=face.ravel()[ii];main=owners[np.arange(len(ii)),ww.argmax(1)]
 return np.where((ray[...,3].ravel()>0)&(main>=0)&((ww*(owners==main[:,None])).sum(1)>.98),main,-1).reshape(ray.shape[:2])
def project(good,bad,own,coords,faces):
 # Evidence is assigned only if nearest positive-weight screen taps are on the
 # correct face. Never lift off-screen support or extend into an adjacent chart.
 h,w=good.shape;y,x=coords.T
 visible=(y>=0)&(y<=h-1)&(x>=0)&(x<=w-1)
 y=np.clip(y,0,h-1);x=np.clip(x,0,w-1)
 i=y.astype(int);j=x.astype(int);dy=y-i;dx=x-j
 support=np.zeros(len(y));opposed=np.zeros(len(y),bool);geom=np.zeros(len(y))
 for a,b,weight in [(0,0,(1-dy)*(1-dx)),(0,1,(1-dy)*dx),(1,0,dy*(1-dx)),(1,1,dx*dy)]:
  ii=(i+a).clip(0,h-1);jj=(j+b).clip(0,w-1);same=(own[ii,jj]==faces)&(faces>=0)
  geom+=weight*same;support+=weight*same*good[ii,jj];opposed|=same&bad[ii,jj]&(weight>0)
 return visible&(geom>.98)&(support>=.75),visible&opposed
def select_votes(positive,veto):
 pos=np.asarray(positive);bad=np.asarray(veto)
 if pos.dtype!=bool or bad.dtype!=bool or pos.shape!=bad.shape or pos.ndim!=2:raise ValueError('expected per-camera votes')
 return (pos.sum(0)>=2)&~bad.any(0)

def refine_compound(frozen,witness,exclude,damaged):
 """Approve precisely the tested compound, never extrapolate from one
 surviving witness to other uncorroborated receivers. A smaller compound
 always needs its own physical measurement, even when the previous was safe."""
 f,w,x=map(np.asarray,(frozen,witness,exclude))
 if f.dtype!=bool or w.dtype!=bool or x.dtype!=bool or w.shape!=f.shape or x.shape!=f.shape:
  raise ValueError('incompatible compound masks')
 if (w&~f).any():raise ValueError('witness outside frozen intervention')
 if f.any() and not damaged and np.array_equal(f,w):return 'accept',f
 keep=f&w&~x if damaged else f&w
 if not keep.any() or np.array_equal(keep,f):return 'abstain',np.zeros_like(f)
 return 'retest',keep
