"""Diagnostic only: estimate finish from one camera, predict the other.
Unlike a comparison at the parent's preferred finish, test each physical
hypothesis at its OWN fit. Never synthesize a replacement pigment."""
import numpy as np
from .measure import srgb

def cross_predict(parent, offer, photo, *, chunk=256):
    p, q, obs = map(np.asarray, (parent, offer, photo))
    if (p.ndim != 4 or p.shape != q.shape or p.shape[1:] != (2, 4, 3)
            or obs.shape != (len(p), 2, 3) or chunk < 1
            or not all(np.isfinite(v).all() for v in (p, q, obs))
            or ((obs < 0) | (obs > 255)).any()):
        raise ValueError("expected two registered cameras, four finishes and RGB")
    h = np.linspace(0, 1, 9, dtype='f')
    m, r = np.meshgrid(h, h, indexing='ij')
    weights = np.stack(((1-m)*(1-r), (1-m)*r, m*(1-r), m*r), -1).reshape(-1, 4)
    permits = np.zeros(len(obs), bool)
    for i in range(0, len(obs), chunk):
        rows = slice(i, i + chunk)
        def error(a):
            radiance = np.einsum('nvfc,sf->nsvc', a[rows], weights, optimize=True)
            return np.abs(srgb(radiance) - obs[rows, None]).mean(-1)
        a, b = error(p), error(q)
        # If any single finish explains the parent within 4 levels in both
        # views, the data do not justify changing its pigment.
        keep = (a.max(2).min(1) > 4) & (obs[rows] < 254).all((1, 2))
        for train, held in ((0, 1), (1, 0)):
            ea, eb = a[:, :, train], b[:, :, train]
            # Every statistically tied one-camera fit must generalize, not
            # just the grid point that eventually does best in the held view.
            pa = ea <= ea.min(1, keepdims=True) + 2
            qb = eb <= eb.min(1, keepdims=True) + 2
            best_parent = np.where(pa, a[:, :, held], np.inf).min(1)
            worst_offer = np.where(qb, b[:, :, held], -np.inf).max(1)
            keep &= (eb.min(1) <= 4) & (worst_offer <= 4) & (best_parent - worst_offer > 3)
        permits[rows] = keep
    return permits
