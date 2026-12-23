"""Diagnostic upper bounds and order-independent attribution from eight *real*
renders. Bit 0 = metal, 1 = roughness, 2 = albedo. An oracle that chooses the
best material independently in each photo pixel is NOT a possible texture.
"""
import numpy as np

def changes(values):
    """Boolean-lattice interaction terms, measured separately in any one space."""
    a=np.asarray(values,dtype='d')
    if a.ndim<1 or a.shape[0]!=8 or not np.isfinite(a).all():
        raise ValueError('eight finite, aligned observations required')
    h=a.copy()
    for bit in (1,2,4):
        for i in range(8):
            if bit&i:h[i]-=h[i^bit]
    return h

def explain(errors,radiance,split=20,margin=2):
    e=np.asarray(errors,dtype='d');L=np.asarray(radiance,dtype='d')
    if (e.ndim!=2 or L.shape!=(8,e.shape[1],3) or e.shape[1]==0 or
            not np.isfinite(e).all() or (e<0).any() or split<=margin or margin<0):
        raise ValueError('require registered foreground errors and linear RGB')
    # Positive contributions here REDUCE the registered photo error.
    H=changes(e[0]-e); optical=changes(L)
    contrib=np.stack([sum(H[i]/int(i).bit_count() for i in range(1,8) if i&bit) for bit in (4,2,1)])
    if not np.allclose(contrib.sum(0),e[0]-e[7]):raise ValueError('incomplete factorial')
    wrong=e[0]>split+margin;right=e[0]<=split-margin
    return dict(observed=e.shape[1],originallyWrong=int(wrong.sum()),originallyRight=int(right.sum()),
        fixedByAny=int((wrong&(e.min(0)<=split-margin)).sum()),fixedByFull=int((wrong&(e[7]<=split-margin)).sum()),
        fixedByAlbedo=int((wrong&(e[4]<=split-margin)).sum()),onlyWhenFinishAvailable=int((wrong&(e[4]>split-margin)&(e.min(0)<=split-margin)).sum()),
        fixedByFinishAlone=int((wrong&(e[:4].min(0)<=split-margin)).sum()),
        fullLoses=int((right&(e[7]>split+margin)).sum()),
        contribution={tag:dict(mean=float(c.mean()),helpsOver3=int((c>3).sum()),harmsOver3=int((c< -3).sum())) for tag,c in zip(['albedo','roughness','metalness'],contrib)},
        meanAbsoluteLinearRGBInteraction={format(i,'03b'):float(abs(optical[i]).mean()) for i in (3,5,6,7)})
