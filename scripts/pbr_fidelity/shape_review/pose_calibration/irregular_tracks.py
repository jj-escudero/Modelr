"""A ragged neighborhood of individually corroborated surface receivers.
No extrapolated camera ray or image color. Each control/evaluation fold needs
two-dimensional support in *both* cameras. Return disjoint physical stencils.
"""
import numpy as np
from scipy.spatial import cKDTree
from .surface_tracks import FOLD

def neighborhoods(pos,normal,xy,diameter):
    p,n,x=(np.asarray(v,'d') for v in (pos,normal,xy))
    if (p.ndim!=2 or p.shape[1]!=3 or n.shape!=p.shape or x.shape!=(len(p),2,2)
            or not all(np.isfinite(v).all() for v in (p,n,x)) or not diameter>0):
        raise ValueError('bad paired receivers')
    if not len(p):return np.empty((0,25),int),np.empty((0,25),bool)
    unit=n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-10)
    coords=np.c_[p/(.035*diameter),x.reshape(-1,4)/11]
    tree=cKDTree(coords);s=tree.query_ball_point(coords,1.35)
    used=np.zeros(len(p),bool);ids=[];masks=[]
    for i in np.argsort([-len(a) for a in s],kind='stable'):
        if used[i]:continue
        neigh=np.asarray(s[i],int);v=x[neigh]-x[i]
        good=(~used[neigh])&((unit[neigh]*unit[i]).sum(1)>.91)&(np.linalg.norm(v,axis=2).max(1)<=11)&(np.linalg.norm(p[neigh]-p[i],axis=1)<.035*diameter)
        can=neigh[good]
        if len(can)<16:continue
        # Farthest point sampling in the two observed camera planes, with
        # separate angular order for interleaving fit & confirmation.
        ix=[i];ds=np.ones(len(can))*np.inf
        for _ in range(min(25,len(can))-1):
            ds=np.minimum(ds,np.linalg.norm(x[can]-x[ix[-1]],axis=2).min(1))
            j=ds.argmax()
            if ds[j]<1.05:break
            ix.append(can[j])
        if len(ix)<16:continue
        ix=np.array(ix);rel=x[ix,0]-x[ix,0].mean(0)
        ix=ix[np.argsort(np.arctan2(rel[:,1],rel[:,0]),kind='stable')]
        a=np.full(25,i);m=np.zeros(25,bool);ok=True
        for fold in (0,1):
            pick=ix[fold::2];slots=np.flatnonzero(FOLD==fold)[:len(pick)]
            if min(np.linalg.eigvalsh(np.cov(x[pick,v].T))[0] for v in (0,1))<.8:ok=False;break
            a[slots]=pick;m[slots]=True
        if ok:used[ix]=True;ids.append(a);masks.append(m)
    return np.array(ids,dtype=int).reshape(-1,25),np.array(masks,dtype=bool).reshape(-1,25)
