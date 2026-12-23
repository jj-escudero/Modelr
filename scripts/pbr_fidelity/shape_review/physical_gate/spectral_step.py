"""Choose only measured channel subsets of a model's clean-step residual.
Scores nominate pigment, never accept it. Each set of channels is tested as an
RGB proposal. Cannot pool favourable individual channels from different views."""
import numpy as np
RECIPES=(1,2,4,3,5,6,7)
def channels(code):
 if code not in RECIPES:raise ValueError('invalid channel subset')
 return np.array([bool(code&(1<<i)) for i in range(3)])
def nominate(eligible,delta):
 g=np.asarray(eligible);d=np.asarray(delta)
 if g.dtype!=bool or g.ndim!=2 or g.shape[0]!=len(RECIPES) or d.shape!=(g.shape[1],3) or not np.isfinite(d).all():raise ValueError('invalid spectral evidence')
 # Smallest observed intervention, not maximum apparent photo improvement.
 # Stable recipe order only breaks exact ties. No untested channel union.
 best=np.full(len(d),np.inf);out=np.zeros(len(d),'B')
 for code,ok in zip(RECIPES,g):
  sel=channels(code);cost=np.abs(d[:,sel].astype(float)).sum(1)
  take=ok&(cost>0)&(cost<best);best[take]=cost[take];out[take]=code
 return out
