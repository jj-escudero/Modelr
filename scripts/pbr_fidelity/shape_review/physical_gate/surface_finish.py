"""QA nomination: estimate nuisance finish on DISJOINT neighboring receivers.
Each neighbor may retain its pigment or take the offer, but its finish is
shared. A target cannot choose the finish at which it gets a better score."""
import numpy as np
from scipy.spatial import cKDTree
from .measure import srgb

def neighbors(position, normal, face, screens, diameter):
    x,n,f,s=map(np.asarray,(position,normal,face,screens))
    if (x.ndim!=2 or x.shape[1]!=3 or n.shape!=x.shape or f.shape!=(len(x),)
            or s.shape!=(len(x),2,2) or not np.isfinite(diameter) or diameter<=0
            or not all(np.isfinite(v).all() for v in (x,n,s))):
        raise ValueError('bad native receivers')
    out=np.full((len(x),8),-1,int)
    if not len(x):return out
    # Radius is relative to the complete mesh, not to the current camera crop.
    dist,idx=cKDTree(x).query(x,k=64,distance_upper_bound=.08*diameter)
    for i,js in enumerate(idx):
        chosen=[];faces={f[i]};pixels=[s[i]]
        for j in js[js<len(x)]:
            if f[j] in faces or np.dot(n[i],n[j])<.85:continue
            if (np.max(np.abs(np.asarray(pixels)-s[j]),axis=2)<3).any():continue
            chosen.append(j);faces.add(f[j]);pixels.append(s[j])
            if len(chosen)==8:break
        if len(chosen)==8:out[i]=chosen
    return out

def independent_finish(parent, offer, photo, neighborhood):
    p,q,g,adj=map(np.asarray,(parent,offer,photo,neighborhood))
    if (p.ndim!=4 or p.shape!=q.shape or p.shape[1:]!=(2,4,3) or g.shape!=(len(p),2,3)
            or adj.shape!=(len(p),8) or adj.dtype.kind not in 'iu'
            or (adj<-1).any() or (adj>=len(p)).any()
            or not all(np.isfinite(v).all() for v in (p,q,g)) or ((g<0)|(g>255)).any()):
        raise ValueError('invalid registered support')
    valid=(adj>=0).all(1);j=adj[valid]
    if j.size and (np.any(j==np.flatnonzero(valid)[:,None]) or (np.diff(np.sort(j,axis=1),axis=1)==0).any()):
        raise ValueError('fit must use independent receivers')
    h=np.linspace(0,1,9,dtype='f');m,r=np.meshgrid(h,h,indexing='ij')
    weights=np.stack(((1-m)*(1-r),(1-m)*r,m*(1-r),m*r),-1).reshape(81,4)
    def errors(a):
        res=np.empty((len(g),81,2),'f')
        for i in range(0,len(g),512):
            sl=slice(i,i+512);res[sl]=abs(srgb(np.einsum('nvfc,sf->nsvc',a[sl],weights,optimize=True))-g[sl,None]).mean(-1)
        return res
    a,b=errors(p),errors(q)
    # A neighbor needs one pigment that explains BOTH its views under this finish.
    evidence=np.minimum(a.max(2),b.max(2));unsat=(g<254).all((1,2))
    ans=np.zeros(len(g),bool);cal=ans.copy()
    for i in np.flatnonzero(valid&unsat):
        ids=adj[i]
        if not unsat[ids].all():continue
        support=[]
        for part in (ids[::2],ids[1::2]):
            residual=evidence[part]
            # Require 3/4 independent witnesses per fold, no averaging away one camera.
            score=np.sort(residual,axis=0)[2]
            support.append((score<=4)&(score<=score.min()+2))
        if not (support[0]&support[1]).any():continue
        cal[i]=True
        plausible=support[0]|support[1]
        ans[i]=a[i].max(1).min()>4 and ((a[i]-b[i])[plausible]>3).all()
    return ans,cal
