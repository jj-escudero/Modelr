"""Restrict a fallback texture to the physical neighbourhood of risky rendered edges."""
import numpy as np
from scipy.spatial import cKDTree


def risky_pairs(old_a, old_b, new_a, new_b, guide_span_a, guide_span_b, visible):
    """Mark pairs near the edge audit threshold, before consulting holdout renders."""
    arrays = [np.asarray(v, dtype=float) for v in
              (old_a, old_b, new_a, new_b, guide_span_a, guide_span_b)]
    visible = np.asarray(visible, dtype=bool)
    if any(v.shape != visible.shape for v in arrays):
        raise ValueError("one observation per endpoint and pair")
    a, b, x, y, ga, gb = arrays
    before, after = abs(b-a), abs(y-x)
    return (visible & np.logical_and.reduce([np.isfinite(v) for v in arrays])
            & (ga >= 0) & (gb >= 0) & (ga < 18) & (gb < 18)
            & (before < 17) & (after > 15) & (after > before + 5))


def mix_near_witnesses(proposal, fallback, positions, witnesses):
    """Blend only the caller's permitted edit rows, in normalized mesh coordinates.

    Empty witness set is a no-op, not an error. This bounds a proposal; it does
    not establish that the result passes six-view or cumulative validation.
    """
    proposal, fallback = map(np.asarray, (proposal, fallback))
    positions, witnesses = (np.asarray(v, dtype=float) for v in (positions, witnesses))
    if (proposal.ndim != 2 or proposal.shape[1] != 3 or proposal.shape != fallback.shape
            or positions.shape != proposal.shape or witnesses.ndim != 2 or witnesses.shape[1] != 3):
        raise ValueError("expected Nx3 rows and Mx3 witness locations")
    if any(not np.isfinite(v).all() for v in (proposal, fallback, positions, witnesses)):
        raise ValueError("nonfinite patch data")
    weight = np.zeros(len(proposal))
    if len(positions) and len(witnesses):
        distance = cKDTree(witnesses).query(positions, k=1)[0]
        weight = np.clip((.012-distance)/.007, 0, 1)
    result = np.rint(proposal.astype(float) + (fallback.astype(float)-proposal)*weight[:,None])
    return result.astype(proposal.dtype), weight
