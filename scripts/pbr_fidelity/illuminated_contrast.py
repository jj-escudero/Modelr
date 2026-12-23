"""Finite differences for neutral edits in encoded albedo levels.

Inputs are *rendered* intensities in the same display units, with the same
geometry, lamps, material, exposure and sample pattern. The output is not a
visibility mask: callers must intersect it with joint surface visibility.
"""
import numpy as np


def neutral_response(minus, nominal, plus, *, step=6., min_slope=.15,
                     max_slope=2.8, curvature_limit=2.5):
    """Return derivative and usable mask. No claim outside the probed interval."""
    args = np.array([step, min_slope, max_slope, curvature_limit], dtype=float)
    if not np.isfinite(args).all() or not (step > 0 and 0 <= min_slope < max_slope and curvature_limit > 0):
        raise ValueError("invalid neutral perturbation or response limits")
    a, b, c = [np.asarray(v, dtype=np.float32) for v in (minus, nominal, plus)]
    if not (a.shape == b.shape == c.shape):
        raise ValueError("renders must have identical shapes")
    valid = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    slope = np.zeros_like(b)
    np.subtract(c, a, out=slope, where=valid)
    slope /= 2 * step
    curvature = np.zeros_like(b)
    np.add(c, a, out=curvature, where=valid)
    np.subtract(curvature, 2 * b, out=curvature, where=valid)
    usable = valid & (slope > min_slope) & (slope < max_slope) & (np.abs(curvature) < curvature_limit)
    return slope, usable
