"""Sparse face connectivity for projecting votes back to an existing UV atlas.
A UV split is not a physical boundary. Identical XYZ alone is not evidence that
two sheets meet: edges are compared using the pre-unwrap source vertex IDs.
"""
from pathlib import Path
import numpy as np
from scipy import sparse


def _faces(a, n):
    a=np.asarray(a)
    if a.ndim!=2 or a.shape[1]!=3 or a.dtype.kind not in 'ui' or np.any(a<0) or np.any(a>=n):
        raise ValueError('invalid triangle indices')
    return a


def mapped_edges(positions, triangles, original_positions, original_triangles):
    p,q=map(np.asarray,(positions,original_positions))
    if any(v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() for v in (p,q)):
        raise ValueError('invalid positions')
    f,g=_faces(triangles,len(p)),_faces(original_triangles,len(q))
    # Identify unique geometric triangles across the two arrays. Sorting XYZ
    # IDs identifies corresponding faces, never whether two faces are joined.
    _,v=np.unique(np.vstack((p,q)),axis=0,return_inverse=True)
    t=np.sort(v[:len(p)][f],axis=1);u=np.sort(v[len(p):][g],axis=1)
    _,labels=np.unique(np.vstack((t,u)),axis=0,return_inverse=True)
    a,b=np.split(labels,[len(t)]);n=labels.max(initial=-1)+1
    count_a=np.bincount(a,minlength=n);count_b=np.bincount(b,minlength=n)
    to=np.full(n,-1,dtype=np.intp);unique=(count_a[a]==1)&(count_b[a]==1)&(np.diff(t,axis=1)>0).all(1)
    to[a[unique]]=np.flatnonzero(unique)
    source_to_current=to[b]
    x=g.ravel();y=np.roll(g,-1,axis=1).ravel()
    low=np.minimum(x,y);high=np.maximum(x,y);order=np.lexsort((high,low));lo,hi=low[order],high[order]
    if not len(lo):return sparse.csr_matrix((len(f),len(f)),dtype=bool)
    start=np.r_[0,np.flatnonzero((lo[1:]!=lo[:-1])|(hi[1:]!=hi[:-1]))+1]
    sel=start[np.diff(np.r_[start,len(lo)])==2];a,b=order[sel],order[sel+1]
    i,j=source_to_current[a//3],source_to_current[b//3]
    ok=(x[a]==y[b])&(y[a]==x[b])&(x[a]!=y[a])&(i>=0)&(j>=0)&(i!=j)
    i,j=i[ok],j[ok]
    return sparse.csr_matrix((np.ones(2*len(i),dtype=bool),(np.r_[i,j],np.r_[j,i])),shape=(len(f),len(f)))


def _mesh(path,stride):
    words=np.fromfile(Path(path),dtype='<u4')
    if len(words)<2:raise ValueError('truncated mesh header')
    n,m=map(int,words[:2])
    if len(words)!=2+stride*n+3*m:raise ValueError('unexpected mesh buffer sizes')
    return words[2:2+3*n].view('<f4').reshape(n,3), words[2+stride*n:].reshape(m,3)


def two_hops(job, source):
    p,f=_mesh(Path(job)/'mesh.tmesh',8);q,g=_mesh(source,6)
    if len(f)!=len(g):raise ValueError('expected the same triangles across UV unwrapping')
    E=mapped_edges(p,f,q,g)
    return (E + E@E + sparse.eye(E.shape[0],format='csr',dtype=bool)).tocsr()


def neighbours(graph, left, right):
    left,right=np.broadcast_arrays(left,right)
    ok=(left>=0)&(right>=0)&(left<graph.shape[0])&(right<graph.shape[1])
    out=np.zeros(ok.shape,dtype=bool)
    if ok.any():out[ok]=np.asarray(graph[left[ok],right[ok]]).ravel()
    return out
