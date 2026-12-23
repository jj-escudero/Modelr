"""Plan optional zooms of a proposed UV edit, independently per supplied view.
Inputs are camera projections and a texture delta, never image error or QA ROIs.
Rectangles use half-open image coordinates (left, top, right, bottom).
"""
import numpy as np


def visible_mass(atlas_delta, uv, visible):
    d = np.asarray(atlas_delta, dtype=float)
    uv = np.asarray(uv, dtype=float)
    visible = np.asarray(visible, dtype=bool)
    if d.ndim != 2 or not d.size or uv.shape != visible.shape + (2,):
        raise ValueError("expected scalar atlas and a UV pair per camera pixel")
    if not np.all(np.isfinite(d) & (d >= 0)):
        raise ValueError("delta must be a nonnegative finite magnitude")
    hit = visible & np.all(np.isfinite(uv) & (uv >= 0) & (uv <= 1), axis=-1)
    mass = np.zeros(visible.shape, dtype=float)
    x, y = (uv[hit] * (np.array(d.shape[::-1]) - 1)).T
    i, j = x.astype(int), y.astype(int)
    i1, j1 = np.minimum(i + 1, d.shape[1]-1), np.minimum(j + 1, d.shape[0]-1)
    fx, fy = x-i, y-j
    mass[hit] = ((1-fy)*((1-fx)*d[j,i]+fx*d[j,i1]) +
                 fy*((1-fx)*d[j1,i]+fx*d[j1,i1]))
    return mass


def plan(mass, previous=(), width=95, budget=1):
    m = np.array(mass, dtype=float, copy=True)
    if m.ndim != 2 or not m.size or not np.all(np.isfinite(m) & (m >= 0)):
        raise ValueError("invalid view footprint")
    if width < 1 or budget < 0 or int(width) != width or int(budget) != budget:
        raise ValueError("invalid tile budget or width")
    h, w = m.shape
    dy, dx = min(h, int(width)), min(w, int(width))
    total = float(m.sum())
    for x, y, r, b in previous:
        if not (0 <= x <= r <= w and 0 <= y <= b <= h):
            raise ValueError("rectangle outside camera")
        m[y:b, x:r] = 0
    before = float(m.sum())
    tiles = []
    for _ in range(int(budget)):
        if not m.any():
            break
        s = np.pad(m.cumsum(0).cumsum(1), ((1,0),(1,0)))
        scores = s[dy:,dx:] - s[:-dy,dx:] - s[dy:,:-dx] + s[:-dy,:-dx]
        y, x = map(int, np.unravel_index(scores.argmax(), scores.shape))
        crop = m[y:y+dy, x:x+dx]
        tiles.append(dict(rect=(x,y,x+dx,y+dy), mass=float(crop.sum())))
        crop[:] = 0
    return dict(total=total, outside_previous=before, remaining=float(m.sum()), tiles=tiles)
