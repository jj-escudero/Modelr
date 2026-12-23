"""Repair violated linear calibration budgets locally. No image content or labels.
Certified refers to these supplied linear rows, not unseen cameras or visual fidelity."""
import numpy as np
from scipy import sparse


def reconcile(matrix, low, high, initial, *, tolerance=.035, max_sweeps=120):
    C=sparse.csr_matrix(matrix,dtype=np.float64,copy=True);C.sum_duplicates();C.eliminate_zeros()
    lo=np.asarray(low,dtype=float);hi=np.asarray(high,dtype=float);x=np.array(initial,dtype=float,copy=True)
    if (lo.shape!=(C.shape[0],) or hi.shape!=lo.shape or x.shape!=(C.shape[1],)
            or not all(np.isfinite(v).all() for v in (C.data,lo,hi,x))
            or (lo>0).any() or (hi<0).any() or tolerance<=0 or max_sweeps<1):
        raise ValueError("expected finite budgets and a feasible unchanged atlas")
    history=[]
    for _ in range(max_sweeps):
        y=C@x;viol=np.maximum(y-hi,lo-y)
        worst=float(np.max(viol,initial=0));history.append(worst)
        if worst<=tolerance:break
        bad=np.flatnonzero(viol>tolerance)
        for i in bad[np.argsort(-viol[bad])]:
            sl=slice(C.indptr[i],C.indptr[i+1]);v=C.data[sl];j=C.indices[sl];dot=v@x[j]
            err=dot-min(hi[i],max(lo[i],dot))
            if abs(err)>tolerance*.2:
                x[j]-=v*(err/(v@v))
    y=C@x;worst=float(np.max(np.maximum(y-hi,lo-y),initial=0))
    return x,dict(converged=worst<=tolerance,max_error=worst,sweeps=len(history),initial_error=history[0])


def reconcile_quantized(matrix, low, high, initial, *, max_sweeps=128, tolerance=1e-8):
    """Repair quantization overflow in signed integral changes, not RGB channels.
    Only move toward the original texel, choosing the least costly single step
    that fixes the row, or the largest reduction when none fixes it yet.
    Always measure the final coupled rows, including those disturbed later.
    """
    C=sparse.csr_matrix(matrix,dtype=float,copy=True);C.sum_duplicates();C.eliminate_zeros()
    lo=np.asarray(low,float);hi=np.asarray(high,float);a=np.asarray(initial,float)
    if (lo.shape!=(C.shape[0],) or hi.shape!=lo.shape or a.shape!=(C.shape[1],)
            or not all(np.isfinite(v).all() for v in (C.data,lo,hi,a))
            or (lo>0).any() or (hi<0).any() or max_sweeps<1 or tolerance<=0):
        raise ValueError("invalid calibration budgets or quantization input")
    x=np.rint(a);initial_l1=np.abs(x).sum()
    for sweep in range(max_sweeps):
        y=C@x;viol=np.maximum(y-hi,lo-y);bad=np.flatnonzero(viol>tolerance)
        if sweep==0: initial_error=float(viol.max(initial=0))
        if not len(bad):break
        for i in bad[np.argsort(-viol[bad])]:
            sl=slice(C.indptr[i],C.indptr[i+1]);v=C.data[sl];j=C.indices[sl];y=v@x[j]
            err=y-np.clip(y,lo[i],hi[i])
            if abs(err)<=tolerance:continue
            gain=np.sign(err)*np.sign(x[j])*v
            # Do not jump across the other side of a narrow interval when a
            # smaller useful step exists. Every step decreases integer L1.
            residual=np.maximum(lo[i]-(y-np.sign(x[j])*v),(y-np.sign(x[j])*v)-hi[i]).clip(0)
            k=np.lexsort((np.abs(gain),np.where(gain>0,residual,np.inf)))[0]
            x[j[k]]-=np.sign(x[j[k]])
    y=C@x;err=float(np.maximum(y-hi,lo-y).max(initial=0))
    return x,dict(converged=err<=tolerance,max_error=err,initial_error=initial_error,
                  sweeps=sweep+1,unit_steps=int(initial_l1-np.abs(x).sum()))
