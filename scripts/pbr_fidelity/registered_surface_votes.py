"""Allocate a registered pixel's evidence across the active texels that actually
contribute to it. Do not treat screen coordinates, UV neighbours or nearby
but disconnected sheets as the same surface. Inactive shares are abstentions."""
import numpy as np
from surface_adjacency import neighbours

def footprint(uv,lookup,active,face,pos,graph,*,span=.008):
    uv=np.asarray(uv,float);lookup=np.asarray(lookup);h,w=lookup.shape
    if (uv.ndim!=2 or uv.shape[1]!=2 or not np.isfinite(uv).all() or (uv<0).any() or (uv>1).any() or span<0 or min(h,w)<1):raise ValueError("invalid registered UV")
    x,y=(uv*[w-1,h-1]).T;i,j=x.astype(int),y.astype(int);fx,fy=x-i,y-j
    ids=np.column_stack([lookup[np.minimum(j+v,h-1),np.minimum(i+u,w-1)] for v,u in ((0,0),(0,1),(1,0),(1,1))]);wt=np.column_stack(((1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy))
    touch=wt>1e-8;valid=(ids>=0)&(ids<len(face));safe=(valid|~touch).all(1);ii=np.where(valid,ids,0)
    anchor=ii[np.arange(len(ii)),wt.argmax(1)];safe&=(face[anchor]>=0)
    for k in range(4):
        safe&=~touch[:,k]|(neighbours(graph,face[anchor],face[ii[:,k]])&(np.linalg.norm(pos[anchor]-pos[ii[:,k]],axis=1)<=span))
    keep=safe[:,None]&touch&active[ii]&valid
    r,c=np.where(keep)
    return r,ids[r,c],wt[r,c]
