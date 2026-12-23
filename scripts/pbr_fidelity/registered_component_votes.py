"""Experimental shape comparison at registered pixels. Match components only
when each is the other's best overlap. Union penalizes displacement, overgrowth
and fragmentation; matching background is not a feature. No landmarks."""
import numpy as np
from scipy import ndimage as nd


def _labels(mask,visible):
    a,_=nd.label(mask&visible)
    count=np.bincount(a.ravel());valid=count>=5
    rim=visible&~nd.binary_erosion(visible)
    valid[a[rim]]=False;valid[0]=False
    return np.where(valid[a],a,0), ((a>0)&~valid[a])


def _quality(ref,im):
    """Zero for unmatched foreground; symmetric mutual best match by IoU."""
    ra=np.bincount(ref.ravel());ba=np.bincount(im.ravel())
    overlap=(ref>0)&(im>0);q=np.zeros(ref.shape,'f')
    if not overlap.any():return q
    pairs,n=np.unique(ref[overlap].astype('int64')*len(ba)+im[overlap],return_counts=True)
    r,b=np.divmod(pairs,len(ba));iou=n/(ra[r]+ba[b]-n)
    rm=np.zeros(len(ra));bm=np.zeros(len(ba));np.maximum.at(rm,r,iou);np.maximum.at(bm,b,iou)
    mutual=(iou==rm[r])&(iou==bm[b])
    # Exact tied matches do not establish which connected trace is correct.
    good=mutual&(np.bincount(r[mutual],minlength=len(ra))[r]==1)&(np.bincount(b[mutual],minlength=len(ba))[b]==1)
    q[overlap]=(good*iou)[np.searchsorted(pairs,ref[overlap].astype('int64')*len(ba)+im[overlap])]
    return q


def votes(guide,parent,trial,visible):
    a,p,b=[np.asarray(z,'f') for z in (guide,parent,trial)];m=np.asarray(visible)
    if a.ndim!=2 or p.shape!=a.shape or b.shape!=a.shape or m.shape!=a.shape or m.dtype!=bool or any(not np.isfinite(z).all() for z in (a,p,b)):raise ValueError('incompatible image')
    total=np.zeros(a.shape,'i');win=total.copy();loss=total.copy()
    for lo,hi in ((1,5),(2,13)):
        # Normalize both kernels inside the available surface, avoiding silhouette bleed.
        den=[nd.gaussian_filter(m.astype('f'),s).clip(.01) for s in (lo,hi)]
        g,x,y=[nd.gaussian_filter(t*m,lo)/den[0]-nd.gaussian_filter(t*m,hi)/den[1] for t in (a,p,b)]
        safe=m&(den[1]>.95)
        if not safe.any():continue
        threshold=max(4.,float(np.percentile(abs(g[safe]),80)))
        for sign in (-1,1):
            (ref,rf),(old,of),(new,nf)=[_labels(sign*z>threshold,safe) for z in (g,x,y)]
            valid=safe&~(rf|of|nf)&((ref>0)|(old>0)|(new>0))
            # Correct removal/creation of false islands matters even without overlap.
            def quality(z):return np.where((ref==0)&(z==0),1.,_quality(ref,z))
            diff=quality(new)-quality(old);total+=valid;win+=valid&(diff>.03);loss+=valid&(diff<-.03)
    return total,win,loss
