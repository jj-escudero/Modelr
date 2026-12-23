"""Smooth only the amplitude of existing neural pigment on an undirected optical
graph. Hard observations are never averaged; mutually contradictory anchors
are vetoes. A component without any positive evidence cannot invent paint."""
import numpy as np
from scipy.sparse import csgraph,coo_matrix
from scipy.sparse.linalg import spsolve
def amplitudes(n,edges,weights,good,bad):
 e,w=np.asarray(edges),np.asarray(weights,dtype=float);g,b=np.asarray(good),np.asarray(bad)
 if n<1 or e.ndim!=2 or e.shape[1]!=2 or not np.issubdtype(e.dtype,np.integer) or (e<0).any() or (e>=n).any() or w.shape!=(len(e),) or not np.isfinite(w).all() or (w<=0).any():raise ValueError('invalid optical graph')
 if g.shape!=(n,) or b.shape!=(n,) or g.dtype!=bool or b.dtype!=bool:raise ValueError('invalid evidence')
 G=coo_matrix((w,e.T),shape=(n,n)).tocsr();G=G.maximum(G.T);G.setdiag(0);G.eliminate_zeros()
 _,c=csgraph.connected_components(G,directed=False);g=g&~b;x=g.astype(float)
 live=np.isin(c,np.unique(c[g]));inside=live&~g&~b
 if inside.any():
  L=csgraph.laplacian(G).tocsr()
  x[inside]=spsolve(L[inside][:,inside],-(L[inside]@x))
 if not np.isfinite(x).all() or x.min() < -1e-7 or x.max()>1+1e-7:raise ValueError('invalid harmonic solution')
 return np.clip(x,0,1)
