"""Known parent pigment & appearance + two registered target observations.
No label, mesh ID, UV, screen coordinates, camera ID or target material.
Channel and camera permutation equivariant as a single-channel regressor.
"""
import numpy as np
def features(parent_albedo,parent_rgb,observed_rgb):
    p,b,o=[np.asarray(v,'f') for v in (parent_albedo,parent_rgb,observed_rgb)]
    if not (p.ndim==3 and p.shape[1:]==(2,3) and b.shape==p.shape==o.shape
            and all(np.isfinite(v).all() for v in (p,b,o))):
        raise ValueError('require registered N x 2 x 3 finite measurements')
    d=o-b
    # Identical features are extracted for each output channel; other-color
    # terms are symmetric. Preserve per-view associations before pooling.
    rows=[]
    for c in range(3):
        others=[i for i in range(3) if i!=c];u=[]
        for x in (p,b,o,d,np.log((o+8)/(b+8))):
            a=x[:,:,c];other=x[:,:,others].mean(2);spread=np.abs(x[:,:,others[0]]-x[:,:,others[1]])
            for v in (a,other,a-other,spread):
                u.extend([v.mean(1),np.abs(v[:,0]-v[:,1])])
        for v in (d[:,:,c]/(b[:,:,c]+12),(d[:,:,c]-d[:,:,others].mean(2))/(b.mean(2)+12)):
            u.extend([v.mean(1),v[:,0]*v[:,1]])
        rows.append(np.stack(u,axis=1))
    return np.stack(rows,axis=1)
