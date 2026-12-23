"""Experimental albedo offer, not an acceptance rule. Estimate a slow RGB gain
from *two actual atlases*, on the physical triangle graph rather than in UV.
No camera, guide colors or QA labels enter the fit. Single opaque primitive.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components, laplacian
from scipy.sparse.linalg import spsolve

FLOOR=.01
def decode(x):
    u=np.asarray(x,dtype=float)/255
    return np.where(u<=.04045,u/12.92,((u+.055)/1.055)**2.4)
def apply_gain(base,g):
    v=np.clip((decode(base)+FLOOR)*np.exp(g)-FLOOR,0,1)
    return np.rint(255*np.where(v<=.0031308,12.92*v,1.055*v**(1/2.4)-.055)).astype('B')
def fit(pos,normal,uv,tri,parent,donor,mr,relative_length=.04):
    p,n,u=np.asarray(pos,'d'),np.asarray(normal,'d'),np.asarray(uv,'d')
    f=np.asarray(tri)
    if (p.ndim!=2 or p.shape[1]!=3 or n.shape!=p.shape or u.shape!=(len(p),2)
        or f.ndim!=2 or f.shape[1]!=3 or not np.issubdtype(f.dtype,np.integer) or not f.size
        or f.min()<0 or f.max()>=len(p) or not all(np.isfinite(v).all() for v in (p,n,u))
        or (u<0).any() or (u>1).any() or not 0<relative_length<1):
        raise ValueError('invalid single-primitive geometry')
    if not all(x.ndim==3 and x.shape==parent.shape and x.shape[2]==3 and x.dtype==np.uint8 for x in (parent,donor,mr)):
        raise ValueError('expected matched RGB8 atlases')
    face=p[f];area2=np.cross(face[:,1]-face[:,0],face[:,2]-face[:,0]);size=np.linalg.norm(area2,axis=1)
    active=size>1e-14;unit=area2/np.maximum(size[:,None],1e-14);center=face.mean(1)
    # Equal-area quadrature pattern; equal face votes would overfit dense tessellation.
    b=np.array([(i+1/3,j+1/3,6-i-j-2/3) for i in range(6) for j in range(6-i)]+[(i+2/3,j+2/3,6-i-j-4/3) for i in range(5) for j in range(5-i)])/6
    xy=(b@u[f])*np.array(parent.shape[1::-1]);x,y=xy.astype(int).clip(0,np.array(parent.shape[1::-1])-1).transpose(2,0,1)
    raw=np.median(np.log((decode(donor[y,x])+FLOOR)/(decode(parent[y,x])+FLOOR)),axis=1).clip(-np.log(2),np.log(2))
    finish=np.median(mr[y,x,1:3],axis=1)
    _,v=np.unique(p,axis=0,return_inverse=True);v=v.ravel()[f];N=len(f)
    # Edge records carry corresponding face-corner IDs, so a UV seam may
    # weld, but faces meeting only at a vertex cannot exchange pigment.
    corners=np.arange(3*N).reshape(N,3)
    h=corners.ravel();t=np.roll(corners,-1,axis=1).ravel()
    vh,vt=v.ravel()[h],v.ravel()[t];lo=np.minimum(vh,vt);hi=np.maximum(vh,vt)
    order=np.lexsort((hi,lo));starts=np.r_[0,np.flatnonzero((np.diff(lo[order])!=0)|(np.diff(hi[order])!=0))+1,len(h)]
    ix=starts[:-1][np.diff(starts)==2];a,b=order[ix],order[ix+1];i,j=h[a]//3,h[b]//3
    nn=n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-14)
    close=lambda v,w:(nn[f.ravel()[v]]*nn[f.ravel()[w]]).sum(1)>=np.cos(np.deg2rad(30))
    keep=(i!=j)&active[i]&active[j]&(vh[a]==vt[b])&(vt[a]==vh[b])&(lo[a]!=hi[a])&close(h[a],t[b])&close(t[a],h[b])&((unit[i]*unit[j]).sum(1)>=np.cos(np.deg2rad(45)))&(np.max(abs(finish[i]-finish[j]),axis=1)<=32)
    a,b,i,j=[s[keep] for s in (a,b,i,j)]
    dist=np.linalg.norm(center[i]-center[j],axis=1);length=np.linalg.norm(p[f.ravel()[h[a]]]-p[f.ravel()[t[a]]],axis=1)
    w=length/np.maximum(dist,1e-12);mat=coo_matrix((w,(i,j)),shape=(N,N)).tocsr();mat=mat+mat.T
    mass=np.where(active,size*.5,1.);r=relative_length*np.linalg.norm(np.ptp(p,axis=0))
    smooth=spsolve((diags(mass)+r*r*laplacian(mat)).tocsc(),mass[:,None]*raw)
    # Average only inside each traversable corner fan for a shared seam value.
    h1=np.r_[h[a],t[a]];t1=np.r_[t[b],h[b]]
    nc,fan=connected_components(coo_matrix((np.ones(len(h1)),(h1,t1)),shape=(3*N,3*N)),directed=False)
    m=np.repeat(mass,3);den=np.bincount(fan,m,minlength=nc)
    corner=np.stack([np.bincount(fan,m*np.repeat(ch,3),minlength=nc)/den for ch in smooth.T],1)[fan].reshape(N,3,3)
    if not np.isfinite(corner).all():raise ValueError('invalid surface solution')
    return corner,dict(faces=N,passableEdges=len(a),components=connected_components(mat,directed=False)[0],physicalLength=float(r))

def raster(uv,faces,corners,parent):
    """Actual GLB sample centers; no transport through empty chart gutter."""
    h,w=parent.shape[:2];out=parent.copy();seen=np.zeros((h,w),bool);conflict=seen.copy()
    for tri,g in zip(np.asarray(uv,'d')[faces]*[w,h]-.5,corners):
        lo=np.maximum(0,np.ceil(tri.min(0)-1e-8).astype(int));hi=np.minimum([w-1,h-1],np.floor(tri.max(0)+1e-8).astype(int))
        M=(tri[1:]-tri[0]).T
        if np.any(hi<lo) or abs(np.linalg.det(M))<1e-10:continue
        y,x=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1];b=(np.stack([x,y],2)-tri[0])@np.linalg.inv(M).T
        ok=(b.min(2)>=-1e-8)&(b.sum(2)<=1+1e-8);y,x,b=y[ok],x[ok],b[ok]
        color=apply_gain(parent[y,x],g[0]+b@(g[1:]-g[0]))
        conflict[y,x]|=seen[y,x]&(color!=out[y,x]).any(1)
        out[y,x]=color;seen[y,x]=True
    out[conflict]=parent[conflict]
    return out,seen&~conflict
