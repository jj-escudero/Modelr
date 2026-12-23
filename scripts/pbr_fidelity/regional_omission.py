"""Allocate a small number of full-scene material rerenders to counterfactual
groups. These are grouped omissions, not independent per-node interventions."""
import numpy as np
from scipy import sparse


def cohorts(basis, active, groups=4):
    T=sparse.csr_matrix(basis,dtype=float);active=np.asarray(active)
    if active.dtype!=bool or active.shape!=(T.shape[1],) or groups<2 or np.any(T.data<0) or not np.isfinite(T.data).all():
        raise ValueError("invalid physical surface coverage")
    owners=np.flatnonzero(active)
    result=np.full(T.shape[1],-1,dtype=int)
    if not len(owners):return result
    Q=T[:,owners];G=(Q.T@Q).tocsr();G.setdiag(0);G.eliminate_zeros()
    load=np.zeros(groups,dtype=int)
    for i in np.argsort(-G.sum(1).A1,kind='stable'):
        sl=slice(G.indptr[i],G.indptr[i+1]);v=result[owners[G.indices[sl]]];w=G.data[sl];known=v>=0
        cost=np.bincount(v[known],weights=w[known],minlength=groups)
        pick=np.lexsort((np.arange(groups),load,cost))[0]
        result[owners[i]]=pick;load[pick]+=1
    return result


def dominant(K, membership, *, minimum=.15, fraction=.85):
    K=sparse.csr_matrix(K,dtype=float);membership=np.asarray(membership)
    if membership.shape!=(K.shape[1],) or membership.dtype!=bool or not 0<minimum<=1 or not .5<fraction<=1:
        raise ValueError("invalid group selection")
    ids=np.flatnonzero(membership);out=np.full(K.shape[0],-1,dtype=int)
    if len(ids):
        Q=K[:,ids].tocsr();mass=Q.sum(1).A1;rows=np.flatnonzero(mass>=minimum)
        if len(rows):
            S=Q[rows];col=np.asarray(S.argmax(1)).ravel();wt=np.asarray(S[np.arange(len(rows)),col]).ravel()
            ok=wt>=fraction*mass[rows];out[rows[ok]]=ids[col[ok]]
    return out
