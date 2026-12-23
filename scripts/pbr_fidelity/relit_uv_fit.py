"""Experimental shared-UV solve in linear pigment, with robust errors
measured in local display levels. Input sensitivities are measured per ray."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr

def solve(rows,w,target,sensitivity,texel_step,confidence,damp=.16,passes=3):
    rows,w=np.asarray(rows),np.asarray(w); y,j,p,c=map(lambda a:np.asarray(a,float),(target,sensitivity,texel_step,confidence))
    if (p.ndim!=1 or rows.ndim!=2 or rows.shape[1]!=4 or rows.shape!=w.shape or rows.dtype.kind not in 'iu'
        or (rows<0).any() or (rows>=len(p)).any() or y.shape!=(len(rows),) or j.shape!=y.shape or c.shape!=y.shape
        or any(not np.isfinite(a).all() for a in (w,y,j,p,c)) or (w<0).any() or not np.allclose(w.sum(1),1,atol=2e-6)
        or (p<=0).any() or (c<0).any() or (j<0).any() or damp<=0 or passes<1):raise ValueError("invalid radiometric fit")
    v=w*j[:,None]*p[rows]
    H=sparse.csr_matrix((v.ravel(),(np.repeat(np.arange(len(rows)),4),rows.ravel())),shape=(len(rows),len(p)))
    x=np.zeros(len(p))
    for it in range(passes):
        root=np.sqrt(c*(np.minimum(1,9/np.maximum(1,abs(y-H@x))) if it else 1))
        x=lsqr(H.multiply(root[:,None]).tocsr(),root*y,damp=damp,atol=2e-5,btol=2e-5,iter_lim=65)[0]
    return p*x
