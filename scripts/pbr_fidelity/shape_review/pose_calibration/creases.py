"""Independent validation of a frozen camera pose. Only geometry picks the
landmarks: the same shared 3-D crease edges are tested in both registrations."""
import numpy as np
from scipy import ndimage as nd
def geometric_edges(position,faces,cosine=.70):
    p=np.asarray(position,'d');f=np.asarray(faces)
    if f.ndim!=2 or f.shape[1]!=3 or f.min()<0 or f.max()>=len(p):raise ValueError('bad topology')
    # xatlas may duplicate the same source vertex at UV seams. Incidence is
    # position-exact, and nonmanifold edges do not qualify as crease witnesses.
    unique,index=np.unique(p,axis=0,return_inverse=True);tri=index[f]
    n=np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]]);norm=np.linalg.norm(n,axis=1)
    n=n/np.maximum(norm[:,None],1e-14)
    pair=np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1);face=np.tile(np.arange(len(f)),3);perm=np.lexsort((pair[:,1],pair[:,0]));pair=pair[perm];face=face[perm]
    start=np.r_[0,np.flatnonzero(np.any(np.diff(pair,axis=0),axis=1))+1,len(pair)];ix=start[:-1][np.diff(start)==2];a,b=face[ix],face[ix+1]
    sel=(norm[a]>1e-14)&(norm[b]>1e-14)&(a!=b)&((n[a]*n[b]).sum(1)<cosine)&(pair[ix,0]!=pair[ix,1])
    keys=pair[ix[sel]];_,reps=np.unique(index,return_index=True)
    return reps[keys],np.stack([a[sel],b[sel]],1)
def landmarks(screen,faces,raster,edges,adj,n):
    owner,depth,_=raster(screen,faces,n);dist=nd.distance_transform_edt(owner>=0)
    # Three probes per physical edge, independently checked for visibility.
    e=screen[edges];t=np.array([.25,.5,.75]);p=e[:,0,None,:]+t[None,:,None]*(e[:,1,None,:]-e[:,0,None,:]);d=e[:,1,:2]-e[:,0,:2];mag=np.linalg.norm(d,axis=1);tangent=d/np.maximum(mag[:,None],1e-8);normal=tangent[:,[1,0]]*[1,-1]
    px=np.rint(p[...,:2]).astype(int);ok=((px>=1)&(px<n-1)).all((1,2))&(mag>4*n/192)
    x,y=px.clip(0,n-1).transpose(2,0,1);z=depth[y,x];who=owner[y,x]
    ok &= ((dist[y,x]>5*n/192)&(abs(z-p[...,2])<.025)&((who==adj[:,0,None])|(who==adj[:,1,None]))).all(1)
    return p[...,:2],normal,ok
def response(rgb,xy,normals,n):
    im=np.asarray(rgb,'f')
    # Derivative in normalized screen coordinates, not a local edge search.
    sigma=max(.9,n/300);gx=nd.gaussian_filter(im,[sigma,sigma,0],order=(0,1,0))*sigma
    gy=nd.gaussian_filter(im,[sigma,sigma,0],order=(1,0,0))*sigma
    coords=xy[...,::-1].transpose(2,0,1)
    sample=lambda g:np.stack([nd.map_coordinates(g[:,:,i],coords,order=1,mode='nearest') for i in range(3)],axis=2)
    dx,dy=sample(gx),sample(gy);a,b=normals[:,0,None,None],normals[:,1,None,None]
    perp=np.sqrt(np.mean((dx*a+dy*b)**2,axis=2));par=np.sqrt(np.mean((dx*b-dy*a)**2,axis=2))
    return np.median((perp-.5*par).clip(-32,32),axis=1)
