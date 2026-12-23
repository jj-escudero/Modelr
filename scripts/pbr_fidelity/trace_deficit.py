"""Require a defect on the CURRENT material, not just historical guide seeds.
One vote per independent cross-section, tolerant of 2 native pixels of registration.
Does not interpret neutral exposure changes as missing pigment."""
import numpy as np
from scipy import ndimage as nd

def deficit(old,target,host,valid):
 """Arrays [sections, transverse samples, RGB], equispaced at 1 pixel. Rows are 3px apart."""
 if old.shape!=target.shape or host.shape!=old.shape or valid.shape!=old.shape[:2]:raise ValueError('Perfil incompatible')
 if old.shape[1]<9:return False,{}
 # Subtract the interpolated receiver substrate. Remove common-mode (illumination) residual.
 def pigment(a):
  d=a-host;return d-d.mean(-1,keepdims=True)
 now,goal=map(pigment,(old,target));ref=goal[:,2:-2];v=valid[:,2:-2].copy()
 for shift in (-2,-1,1,2):v &= valid[:,2+shift:old.shape[1]-2+shift]
 # Do not let shoulder background pixels dominate the decision.
 amp=np.linalg.norm(ref,axis=-1);v&=(amp>np.maximum(12,.25*amp.max(1))[:,None])
 reliable=v.sum(1)>=4
 def rms(a):return np.sqrt((np.sum(a*a,axis=-1)*v).sum(1)/np.maximum(1,v.sum(1)))
 error=np.min(np.stack([rms(now[:,2+i:old.shape[1]-2+i]-ref) for i in range(-2,3)]),axis=0)
 strength=rms(ref);relative=error/np.maximum(strength,1)
 bad=reliable&(relative>.35)&(error>12)
 run=max([sl[0].stop-sl[0].start for sl in nd.find_objects(nd.label(bad)[0])] or [0])
 info=dict(secciones=int(reliable.sum()),discrepantes=int(bad.sum()),racha=run,
           error_relativo_mediano=round(float(np.median(relative[reliable])),3) if reliable.any() else None)
 return bool(run>=4 and bad.sum()>=.25*reliable.sum()),info
