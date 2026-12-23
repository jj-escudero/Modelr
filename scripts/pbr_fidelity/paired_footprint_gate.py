"""Experimental, not a Paint default. Attribute paired observations to changed
UV taps; require corroborated improvement and veto measured reversals across
views. Never accepts an absolute reference color as a pigment proposal.
"""
import numpy as np


class FootprintGate:
    def __init__(self, size):
        if size <= 0:
            raise ValueError("empty proposal")
        self.size = size
        self.support = np.zeros(size, bool)
        self.veto = np.zeros(size, bool)

    def camera(self, taps, weights, fold, material_gain, intrinsic_gain, *, tolerance=3):
        """One registered camera/scale. -1 labels an unchanged corner.
        Input rows must already exclude occlusion and discontinuous coverage.
        Positive gains are reductions of error. Folds are not separate views.
        """
        i, w = np.asarray(taps), np.asarray(weights)
        fold, lit, raw = map(np.asarray, (fold, material_gain, intrinsic_gain))
        if (i.ndim != 2 or i.shape[1] != 4 or w.shape != i.shape or
            i.dtype.kind != 'i' or (i < -1).any() or (i >= self.size).any() or
            any(a.shape != (len(i),) for a in (fold,lit,raw)) or
            not np.isin(fold, [0,1]).all() or not np.isfinite(w).all() or
            (w < 0).any() or not np.allclose(w.sum(1),1,atol=1e-6) or
            not np.isfinite([lit,raw]).all() or not np.isfinite(tolerance) or tolerance <= 0):
            raise ValueError("invalid paired camera evidence")
        # A tap with appreciable weight can veto. Positive evidence must come
        # from a ray primarily on the edited support, in two spatial folds.
        rows,cols=np.where((i>=0)&(w>=.125))
        ids=i[rows,cols]; weight=w[rows,cols]
        informative=(w*(i>=0)).sum(1)>=.5
        neg=(lit < -tolerance)|(raw < -tolerance)
        pos=informative&(lit>tolerance)&(raw>=0)
        veto=np.bincount(ids[neg[rows]],minlength=self.size)>0
        backed=np.ones(self.size,bool)
        for f in (0,1):
            hit=(pos&(fold==f))[rows]
            backed &= np.bincount(ids[hit],weights=weight[hit],minlength=self.size)>=.5
        self.support |= backed
        self.veto |= veto
        return dict(rays=len(i), supported=int(backed.sum()), vetoed=int(veto.sum()))

    def keep(self):
        return self.support & ~self.veto
