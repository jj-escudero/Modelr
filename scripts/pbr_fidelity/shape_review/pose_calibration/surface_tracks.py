"""Appearance-only verification of registered 3-D surface patches. Each source
pixel has its own triangle/barycentrics, NOT a flat 2-D patch at the other
view. A displaced maximum is diagnostic, never permission to warp the photo.
"""
import numpy as np
from scipy import ndimage as nd

DELTA=np.array([(x,y) for y in (-3,0,3) for x in (-3,0,3)])
ZERO=int(np.flatnonzero((DELTA==0).all(1))[0])
OFF=np.array([(x,y) for y in (-4,-2,0,2,4) for x in (-4,-2,0,2,4)])
FOLD=np.indices((5,5)).sum(0).ravel()%2

def map_points(face,bary,faces,screen):
    face=np.asarray(face);bary=np.asarray(bary,'d');f=np.asarray(faces);v=np.asarray(screen,'d')
    if (bary.shape!=face.shape+(3,) or f.ndim!=2 or f.shape[1]!=3 or
            not np.issubdtype(face.dtype,np.integer) or not np.issubdtype(f.dtype,np.integer) or
            v.ndim!=2 or v.shape[1]!=3 or not f.size or f.min()<0 or f.max()>=len(v) or
            np.any(face>=len(f)) or not np.isfinite(bary).all() or not np.isfinite(v).all()):
        raise ValueError('invalid native projection')
    return (bary[...,None]*v[f[face.clip(0)]]).sum(-2)

def tracks(ids,ba,geom,faces,src,dst,other,ma,mb):
    """IDs zero-based (-1 background), 512 native pixel centers. Reject
    discontinuous geometry and require target four-tap visibility per sample."""
    n=ids.shape[0]
    if ids.shape!=(n,n) or other.shape!=ids.shape or ma.shape!=ids.shape or mb.shape!=ids.shape:raise ValueError('raster mismatch')
    y,x=np.mgrid[8:n-8:8,8:n-8:8].reshape(2,-1)
    xy=np.stack((x,y),1)[:,None]+OFF[None];x,y=xy.transpose(2,0,1)
    who=ids[y,x];b=ba[y,x];sx=map_points(who,b,faces,src)
    if np.max(abs(sx[who>=0,:2]-xy[who>=0]),initial=0)>.02:raise ValueError('native screen / barycentric mismatch')
    tx=map_points(who,b,faces,dst)[...,:2];pos=map_points(who,b,faces,geom)
    dx,dy=tx.transpose(2,0,1);u=np.floor(dx).astype(int).clip(0,n-2);v=np.floor(dy).astype(int).clip(0,n-2)
    good=(who>=0)&(nd.distance_transform_edt(ma)[y,x]>5)&(dx>6)&(dy>6)&(dx<n-7)&(dy<n-7)
    safe=nd.distance_transform_edt(mb)>8
    for i,j in [(0,0),(0,1),(1,0),(1,1)]:good&=(other[v+i,u+j]==who)&safe[v+i,u+j]
    # Absolute bound in units of mesh bounding-box diagonal: reject pairs
    # crossing an occluder. Also require resolved 2-D extent in both views.
    span=np.linalg.norm(np.ptp(geom,axis=0));good&=(np.linalg.norm(pos-pos[:,12:13],axis=2)<.05*span)
    sel=(good[:,12]&(good[:,FOLD==0].sum(1)>=9)&(good[:,FOLD==1].sum(1)>=8))
    # Weighted area: an edge-on patch cannot verify a two-dimensional texture.
    m=good[:,:,None];ct=(tx*m).sum(1)/m.sum(1).clip(1);d=(tx-ct[:,None])*m
    cov=d.transpose(0,2,1)@d/m.sum(1)[:,:,None].clip(1);sel &=np.linalg.eigvalsh(cov)[:,0]>=.8
    return xy[sel],tx[sel],good[sel]

def correlations(a,b,mask):
    """Channel-centered normalized correlation across only visible taps."""
    w=mask[...,None];n=w.sum(1).clip(1);aa=(a-(a*w).sum(1)[:,None]/n[:,None])*w
    bb=(b-(b*w).sum(1)[:,None]/n[:,None])*w
    aa=aa-0.;va=(aa*aa).sum((1,2));vb=(bb*bb).sum((1,2));den=np.sqrt(va*vb)
    score=np.divide((aa*bb).sum((1,2)),den,out=np.zeros_like(den),where=den>0)
    return score,np.sqrt(np.minimum(va,vb)/(3*n[:,0]))

def pick(ref,offers,mask):
    ref=np.asarray(ref,'d');offers=np.asarray(offers,'d');mask=np.asarray(mask)
    if (ref.ndim!=3 or ref.shape[1:]!=(25,3) or offers.shape!=(len(DELTA),)+ref.shape or mask.shape!=ref.shape[:2] or mask.dtype!=bool or not np.isfinite(ref).all() or not np.isfinite(offers).all()):
        raise ValueError('invalid paired patches')
    choices=[];permit=np.ones(len(ref),bool);ids=np.arange(len(ref))
    for f in (0,1):
        m=mask&(FOLD==f)[None];evals=[correlations(ref,b,m) for b in offers];score,std=map(np.stack,zip(*evals));best=score.argmax(0);top=score[best,ids];nxt=np.partition(score,-2,axis=0)[-2];permit&=(m.sum(1)>=8)&(top>.65)&(top-nxt>.10)&(std[best,ids]>4)
        choices.append(best)
    return np.where(permit&(choices[0]==choices[1]),choices[0],-1)
