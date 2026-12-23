"""Experimental, conservative evidence for the polarity of a proposed inset.
The angular light estimate must come from an external convex rim on the same
material; this is not calibrated metric depth nor proof against trompe-l'oeil.
No asset identifiers, camera-specific orientation, pixel positions or target
colors. Uses uniformly sampled profiles in feature-width units (8-bit luma)."""
import numpy as np
from scipy import ndimage as nd

def cuenca(s,rel,light):
    """Check a single cross section, fixed physical interval [-1.5, 1.5]."""
    s,rel=np.asarray(s,float),np.asarray(rel,float)
    if (s.ndim!=1 or s.shape!=rel.shape or len(s)<35 or not np.isfinite(s).all()
        or not np.isfinite(rel).all() or not np.isfinite(light) or light==0
        or (np.diff(rel)<=0).any() or rel[0]>-1.42 or rel[-1]<1.42):
        return False
    outer=abs(rel)>1.30
    if sum(rel< -1.30)<3 or sum(rel>1.30)<3:return False
    base=np.polyval(np.polyfit(rel[outer],s[outer],1),rel);d=s-base
    amp=max(3.,np.median(abs(d[outer]))*3)
    cen=abs(rel)<.65
    if cen.sum()<4:return False
    peak=np.quantile(d[cen],.07)
    if peak>=-2.5*amp:return False
    comps,_=nd.label(d< -amp);j=np.argmin(np.where(cen,d,np.inf))
    if not comps[j]:return False
    part=np.where(comps==comps[j])[0];L,R=rel[part[[0,-1]]];w=R-L
    if w<.2 or w>1.55 or max(abs(L),abs(R))>1.15:return False
    hi=(rel>R)&(rel<R+.38*w);lo=(rel<L)&(rel>L-.38*w)
    if not hi.any() or not lo.any():return False
    left,right=[np.quantile(d[q],.84) for q in (lo,hi)]
    lead,trail=(left,right) if light<0 else (right,left)
    return bool(trail>amp and trail>lead+amp)

def signo_bisel(sectors,light_folds,held_error):
    """Require slope excess normalized by surface units per camera pixel at two *interior* rim bands, broad angular coverage and a stable
    held-out transverse light sign. Ignore exterior silhouette rays."""
    if len(sectors)<2:return 0
    for angles in sectors:
        a=np.asarray(angles,float)
        if a.ndim!=2 or a.shape[1]!=3 or len(a)<12 or not np.isfinite(a).all():return 0
        if len(set(a[:,0]))!=len(a) or (a[:,2]<4).any():return 0
        if (a[:,1]>.01).mean()<.8:return 0
    lights=np.asarray(light_folds,float)
    if lights.ndim!=1 or len(lights)<4 or not np.isfinite(lights).all() or not np.isfinite(held_error) or held_error<0:return 0
    sign=np.sign(np.median(lights))
    return int(sign) if (lights*sign>max(4,1.5*held_error)).all() else 0
