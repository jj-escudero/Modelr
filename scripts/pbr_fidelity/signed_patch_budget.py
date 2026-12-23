"""Limit existing signed atlas changes against projected budgets. Zero change must
be feasible; never reverse a proposed texel's direction or enlarge its magnitude."""
import numpy as np


def limit_steps(rows, coefficients, lower, upper, count, *, max_passes=32):
    """rows indexes native gains; effective observations are sum(coefficients * gains).
    When an observation exceeds a bound, only its offending signed contributors
    shrink. Falls back to cancellation-independent bounds if propagation stalls."""
    rows=np.asarray(rows); a=np.asarray(coefficients,dtype=float)
    lo,hi=(np.asarray(x,dtype=float) for x in (lower,upper))
    if (rows.ndim!=2 or a.shape!=rows.shape or rows.dtype.kind not in 'iu'
            or lo.shape!=(len(a),) or hi.shape!=lo.shape or count<0
            or not all(np.isfinite(v).all() for v in (a,lo,hi))
            or (lo>0).any() or (hi<0).any() or ((rows<0)|(rows>=count)).any()):
        raise ValueError("invalid or infeasible signed budget")
    gains=np.ones(count)
    if not len(rows):return gains
    for _ in range(max_passes):
        terms=a*gains[rows]; y=terms.sum(1)
        high=y>hi+1e-6; low=y<lo-1e-6; bad=high|low
        if not bad.any():return gains
        positive=np.where(high[bad,None],terms[bad]>0,terms[bad]<0)
        mass=np.where(positive,abs(terms[bad]),0).sum(1)
        over=np.where(high[bad],y[bad]-hi[bad],lo[bad]-y[bad])
        scale=(1-over/np.maximum(mass,1e-20)).clip(0,1)
        rr=rows[bad]; np.minimum.at(gains,rr[positive],(gains[rr]*scale[:,None])[positive])
    # Bounds remain valid if a different overlapping row later lowers any gain.
    terms=a*gains[rows]
    for sign,cap in ((1,hi),(-1,-lo)):
        contributing=terms*sign>0; mass=np.maximum(0,terms*sign).sum(1)
        bad=mass>cap+1e-6
        if bad.any():
            rr=rows[bad]; use=contributing[bad]
            scale=np.minimum(1,cap[bad]/mass[bad])
            np.minimum.at(gains,rr[use],(gains[rr]*scale[:,None])[use])
    return gains
