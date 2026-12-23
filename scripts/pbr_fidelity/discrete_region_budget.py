"""Experimental: one pre-rendered action (or the parent) per UV region.
Linear constraints act on the actual *rounded* deltas, not nominal opacity.
Rows involving just one region can eliminate options without a MIP row.
"""
import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp


class RegionBudget:
    def __init__(self, owners, utility):
        self.owners = np.asarray(owners)
        self.utility = np.asarray(utility, dtype=float)
        if (self.owners.ndim != 1 or self.owners.size == 0
                or self.owners.shape != self.utility.shape
                or not np.isfinite(self.utility).all()
                or not np.issubdtype(self.owners.dtype, np.integer)
                or np.any(self.owners < 0)):
            raise ValueError("invalid action table")
        self.allowed = np.ones(len(self.utility), bool)
        self.rows, self.upper = [], []

    def add(self, mat, lo, hi):
        m = sparse.csr_matrix(mat,dtype=float,copy=True)
        m.sum_duplicates(); m.eliminate_zeros()
        lo, hi = np.asarray(lo), np.asarray(hi)
        if (lo.shape != (m.shape[0],) or hi.shape != lo.shape
                or m.shape[1] != len(self.allowed)
                or not all(np.isfinite(a).all() for a in (m.data,lo,hi))
                or (lo > 0).any() or (hi < 0).any()):
            raise ValueError("parent must be feasible")
        # Bounds ignoring exclusivity safely drop tautological rows.
        idx = np.flatnonzero((m.maximum(0).sum(1).A1 > hi) |
                             (m.minimum(0).sum(1).A1 < lo))
        if not len(idx): return
        m, lo, hi = m[idx], lo[idx], hi[idx]
        owners = self.owners[m.indices]
        same = (np.minimum.reduceat(owners,m.indptr[:-1]) ==
                np.maximum.reduceat(owners,m.indptr[:-1]))
        r = np.repeat(np.arange(len(same)),np.diff(m.indptr))
        bad = same[r] & ((m.data < lo[r]) | (m.data > hi[r]))
        self.allowed[m.indices[bad]] = False
        if not same.all():
            sel = ~same
            self.rows.extend([m[sel],-m[sel]])
            self.upper.extend([hi[sel],-lo[sel]])

    def solve(self):
        n = len(self.allowed)
        _, inverse = np.unique(self.owners,return_inverse=True)
        one = sparse.csr_matrix((np.ones(n),(inverse,np.arange(n))))
        mat = sparse.vstack([one,*self.rows],format='csr')
        b = np.concatenate([np.ones(one.shape[0]),*self.upper])
        res = milp(-self.utility,integrality=np.ones(n),
                   bounds=Bounds(0,self.allowed.astype(float)),
                   constraints=LinearConstraint(mat,-np.inf,b))
        if not res.success: raise RuntimeError(res.message)
        take = res.x > .5
        if np.any(mat @ take > b + 1e-6) or np.any(take & ~self.allowed):
            raise RuntimeError("invalid integer assignment")
        return take
