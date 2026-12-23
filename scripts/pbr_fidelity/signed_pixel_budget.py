"""Conservative one-sided tap budgets. If modelled radiance and pigment are
linear in the retained fractions, ANY subset of the bounded changes satisfies
the per-ray limits. This is not a certificate for a nonlinear renderer."""
import numpy as np


def constrain(rows, columns, effects, lo, hi, limits):
    rows,columns=np.asarray(rows),np.asarray(columns)
    d,lo,hi=map(np.asarray,(effects,lo,hi))
    if (not isinstance(limits,np.ndarray) or limits.ndim!=1 or limits.dtype.kind!="f" or
        rows.ndim!=1 or columns.shape!=rows.shape or rows.dtype.kind not in 'iu' or
        columns.dtype.kind not in 'iu' or d.ndim!=2 or len(d)!=len(rows) or
        lo.ndim!=2 or hi.shape!=lo.shape or lo.shape[1]!=d.shape[1] or
        (rows<0).any() or (columns<0).any() or (rows>=len(lo)).any() or
        (columns>=len(limits)).any() or not np.isfinite(d).all() or
        not np.isfinite([lo,hi]).all() or (lo>0).any() or (hi<0).any()):
        raise ValueError("invalid paired ray budgets")
    for ch in range(d.shape[1]):
        for sign,room in [(1,hi[:,ch]),(-1,-lo[:,ch])]:
            v=sign*d[:,ch];e=v>0
            if not e.any():continue
            r=rows[e];total=np.bincount(r,weights=v[e],minlength=len(lo))
            alpha=np.minimum(1,room[r]/total[r])
            np.minimum.at(limits,columns[e],alpha)
