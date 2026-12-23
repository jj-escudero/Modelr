"""Sparse upper bound on paired RGB-L1 error for independent region steps in [0,1].
Inputs use the same rendered sample and bilinear addressing as the caller.
The bound applies before quantization, not to an arbitrary PBR shader.
"""
import numpy as np
from scipy import sparse

def coefficients(g,px,delta,owned,weights,N,segments=1):
 # For each ray partition its edit by region before bounding absolute loss.
 # Mixed regions share the baseline residual in proportion to edited coverage.
 # This preserves cancellation of opposite-signed texels WITHIN one region.
 if type(segments) is not int or segments<1:raise ValueError("positive segment count required")
 n=len(g);rr,cc=np.where((owned>=0)&(weights>0));labels=owned[rr,cc]
 code,inv=np.unique(rr*N+labels,return_inverse=True)
 mass=np.bincount(inv,weights=weights[rr,cc]);tot=np.bincount(rr,weights=weights[rr,cc],minlength=n)
 r,c=np.divmod(code,N);share=mass/tot[r]
 dd=np.stack([np.bincount(inv,weights=weights[rr,cc]*delta[rr,cc,j]) for j in range(3)],axis=1)
 err=px[r]-g[r];move=dd/share[:,None];prev=abs(err)
 # Columns are grouped by segment. Filling the segments of each region from
 # left to right yields chords on smaller intervals, rather than a straight
 # line across the minimum of the absolute error.
 blocks=[]
 for j in range(1,segments+1):
  now=abs(err+(j/segments)*move)
  blocks.append(sparse.csr_matrix(((now-prev).mean(1)*share,(r,c)),shape=(n,N)))
  prev=now
 return sparse.hstack(blocks,format='csr') if segments>1 else blocks[0]
