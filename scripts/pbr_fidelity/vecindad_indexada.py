"""Conservative one-ring of the exact pre-unwrapping mesh. Never bridge two
touching but disconnected parts merely because their positions match."""
from pathlib import Path
import numpy as np
def indexed_ring(pos,faces,original_pos,original_faces):
    # Use exact binary position keys; no epsilon welding. Reject invalid frames.
    p,s=[np.ascontiguousarray(q,dtype='<f4') for q in (pos,original_pos)]
    f,g=map(np.asarray,(faces,original_faces))
    for v,t in [(p,f),(s,g)]:
        if (v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or t.ndim!=2 or
            t.shape[1]!=3 or len(t)==0 or not np.issubdtype(t.dtype,np.integer) or
            t.min()<0 or t.max()>=len(v)):raise ValueError('Malla inválida')
    if len(f)!=len(g):raise ValueError('Número de caras diferente')
    _,ids=np.unique(np.vstack([p.view('<u4'),s.view('<u4')]),axis=0,return_inverse=True)
    u,v=ids[:len(p)],ids[len(p):];uf,vf=u[f],v[g]
    # Require the same multiset, including duplicate/degenerate triangles.
    def canonical(t):
        q=np.sort(t,axis=1);return q[np.lexsort(q.T[::-1])]
    if not np.array_equal(canonical(uf),canonical(vf)):raise ValueError('Topología incompatible')
    count=np.bincount(v,minlength=len(p)+len(s))
    adj=np.tile(np.arange(len(f))[:,None],(1,4));edges={}
    for i,tri in enumerate(uf):
        if len(set(tri))<3:continue
        for j,(a,b) in enumerate(zip(tri,np.roll(tri,-1))):
            if count[a]!=1 or count[b]!=1:continue
            edges.setdefault((min(a,b),max(a,b)),[]).append((i,j,a<b))
    for group in edges.values():
        if len(group)==2 and group[0][2]!=group[1][2]:
            (a,j,_),(b,k,_)=group;adj[a,j]=b;adj[b,k]=a
    return adj
def from_files(job,src):
    w=np.fromfile(Path(job)/'mesh.tmesh','<u4');o=np.fromfile(src,'<u4')
    if len(w)<2 or len(o)<2:raise ValueError('Cabecera incompleta')
    n,f=map(int,w[:2]);m,h=map(int,o[:2])
    if len(w)!=2+8*n+3*f or len(o)!=2+6*m+3*h:raise ValueError('Longitud de malla incorrecta')
    return indexed_ring(w[2:2+3*n].view('<f4').reshape(n,3),w[2+8*n:].reshape(f,3),
                        o[2:2+3*m].view('<f4').reshape(m,3),o[2+6*m:].reshape(h,3))
