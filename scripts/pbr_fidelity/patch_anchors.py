"""Find review locations on registered renders of the *current* UV texture.

Inputs use native Paint camera pixels (512 at default settings), linear
coordinates in the normalized model frame and luminance on the 0..255 scale.
Ranking selects where to inspect; a high score does not authorize painting.
No inference, mesh mutation or file access.
"""
import numpy as np
from scipy import ndimage as nd


def rank_view(guide, rendered, visible, positions, *, max_count=6,
              separation_px=48, min_score=5.0):
    """Return image/3D locations of persistent, structured luminance errors."""
    guide, rendered = np.asarray(guide, dtype=float), np.asarray(rendered, dtype=float)
    visible, positions = np.asarray(visible, dtype=bool), np.asarray(positions)
    if (guide.ndim != 2 or rendered.shape != guide.shape or visible.shape != guide.shape
            or positions.shape != (*guide.shape, 3) or min(guide.shape) < 2):
        raise ValueError("Expected registered H×W luminance, visibility and H×W×3 positions")
    if min_score <= 0 or separation_px <= 0 or max_count < 0:
        raise ValueError("Invalid selection parameters")
    if not (np.isfinite(guide).all() and np.isfinite(rendered).all()):
        raise ValueError("Non-finite luminance")
    eligible = visible & np.isfinite(positions).all(axis=2)
    if not eligible.any() or max_count == 0:
        return []

    def band(image):
        return nd.gaussian_filter(image, .5) - nd.gaussian_filter(image, 1.9)

    ref, prior = band(guide), band(rendered)
    residual = np.abs(ref - prior)
    # Discount an apparent error if a small registration shift can explain it.
    for offset in ((-2, 0), (2, 0), (0, -2), (0, 2)):
        shifted = nd.shift(prior, offset, order=0, mode="nearest", prefilter=False)
        residual = np.minimum(residual, np.abs(ref - shifted))

    gy, gx = np.gradient(nd.gaussian_filter(guide, 1))
    xx, xy, yy = [nd.gaussian_filter(z, 3) for z in (gx*gx, gx*gy, gy*gy)]
    # Smaller eigenvalue of the structure tensor: favor detail defined in
    # two directions rather than a single bright silhouette.
    strength = np.sqrt(np.maximum(0, (xx + yy - np.hypot(xx-yy, 2*xy)) / 2))
    score = nd.gaussian_filter((residual.clip(0, 40)*strength.clip(0, 25))**.75 * eligible, 6)
    ygrid, xgrid = np.ogrid[:guide.shape[0], :guide.shape[1]]
    anchors = []
    for _ in range(max_count):
        if not eligible.any():
            break
        y, x = np.unravel_index(np.argmax(np.where(eligible, score, -np.inf)), guide.shape)
        if score[y, x] < min_score:
            break
        anchors.append(dict(x=int(x), y=int(y), pos=positions[y, x].tolist(), score=float(score[y, x])))
        eligible &= (xgrid-x)**2 + (ygrid-y)**2 >= separation_px**2
    return anchors


def select_distinct_surface(anchors, *, max_count=6, separation_3d=.065):
    """Deduplicate camera proposals using 3D distance, not UV distance.

    Equal scores retain input order (supply a stable camera order).
    """
    if max_count < 0 or separation_3d < 0:
        raise ValueError("Invalid selection parameters")
    chosen = []
    for a in sorted(anchors, key=lambda a: -a["score"]):
        if len(chosen) >= max_count:
            break
        p = np.asarray(a["pos"], dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all() or not np.isfinite(a["score"]):
            raise ValueError("Invalid surface proposal")
        if all(np.linalg.norm(p-b["pos"]) > separation_3d for b in chosen):
            chosen.append(a)
    return chosen
