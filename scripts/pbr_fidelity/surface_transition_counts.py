"""Count paired transitions *per visible surface region* for one frozen view.
A region id is shared across cameras; pixel coordinates need not correspond.
Callers supply registered observations and a joint visibility mask. Reports
are diagnostic, not permission to promote a texture or compensate one view
with another. Errors must already use the same units in both images.
"""
import numpy as np


def summarize(region, visible, before, after, *, correct, noise):
    region, visible, before, after = map(np.asarray, (region, visible, before, after))
    if (region.dtype.kind not in 'iu' or visible.dtype != bool or
            not (region.shape == visible.shape == before.shape == after.shape)):
        raise ValueError("expected registered region, visibility and error maps")
    if not np.isfinite([correct, noise]).all() or min(correct, noise) < 0:
        raise ValueError("invalid error thresholds")
    keep = visible & (region >= 0)
    a, b = before[keep].astype(float), after[keep].astype(float)
    if not np.isfinite([a, b]).all() or (a < 0).any() or (b < 0).any():
        raise ValueError("visible samples must have finite nonnegative errors")
    ids, i = np.unique(region[keep], return_inverse=True)
    gain, loss = a-b > noise, b-a > noise
    ok, now = a <= correct, b <= correct
    fields = dict(visible=np.ones(a.size), improved=gain, regressed=loss,
                  tied=~(gain|loss), recovered=(~ok)&now&gain,
                  spoiled=ok&(~now)&loss, gain_magnitude=(a-b)*gain,
                  loss_magnitude=(b-a)*loss)
    cols = {k:np.bincount(i, weights=v, minlength=len(ids))
            for k,v in fields.items()}
    return {int(key):{k:(float(v[j]) if k.endswith('magnitude') else int(v[j]))
                      for k,v in cols.items()} for j,key in enumerate(ids)}
