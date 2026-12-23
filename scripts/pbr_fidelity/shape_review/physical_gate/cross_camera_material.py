"""Diagnostic identifiability of one of eight real BRDF-map combinations at a
paired 3-D receiver. One camera nominates WITHOUT seeing the second camera,
its labels, or the alternate lamp. No selected RGB ever leaves this module."""
import numpy as np

def diagnose(fit,held,*,minimum=3):
    f,h=map(lambda a:np.asarray(a,'d'),(fit,held))
    if (f.ndim!=3 or f.shape[1:]!=(2,8) or h.shape!=f.shape
            or not all(np.isfinite(v).all() and (v>=0).all() for v in (f,h)) or minimum<=0):
        raise ValueError('require registered errors for same receivers, 2 cameras and 8 physical arms')
    g=f[:,:,:1]-f;b=h[:,:,:1]-h;shared=(g>minimum).all(1);stable=shared&(b>minimum).all(1)
    avail=lambda mat:mat.any(1)
    # For exact ties prefer parent, then fewer changed maps, then albedo-only,
    # roughness-only, metal-only. The ordering is NOT picked from photo scores.
    order=np.array([0,4,2,1,6,5,3,7]);out={}
    for i in (0,1):
        a=order[np.argmax(g[:,i,order],axis=1)];x=np.arange(len(a));chosen=g[x,i,a]>minimum
        cross=g[x,1-i,a];alt=b[x,:,a].min(1)
        out[str(i)]=dict(nominated=int(chosen.sum()),confirmed=int((chosen&(cross>minimum)).sum()),
            contradicted=int((chosen&(cross< -minimum)).sum()),confirmedBothLamps=int((chosen&(cross>minimum)&(alt>minimum)).sum()),
            arms=np.bincount(a[chosen],minlength=8).tolist())
    return dict(n=len(g),separateOptima=int((g.max(2)>minimum).all(1).sum()),jointOptimum=int(avail(shared).sum()),
            jointBothLamps=int(avail(stable).sum()),albedoBothLamps=int(stable[:,4].sum()),
            finishOpensBothLamps=int((avail(stable)&~stable[:,4]).sum()),
            finishAloneBothLamps=int(avail(stable[:,1:4]).sum()),directions=out)
