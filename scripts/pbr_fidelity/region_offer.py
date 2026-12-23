"""Rebase a cached local albedo hypothesis before measuring it under PBR."""
import numpy as np


def bounded_offer(parent, source_parent, proposed, support):
    """Only transfer new proposal pixels inside independently verified support.
    Never restore the old source texture where an older branch abstained."""
    p, s, q = map(np.asarray, (parent, source_parent, proposed))
    mask = np.asarray(support)
    if (p.shape != s.shape or p.shape != q.shape or p.ndim != 3 or p.shape[-1] != 3
            or any(t.dtype != np.uint8 for t in (p,s,q))
            or mask.shape != p.shape[:2] or mask.dtype != bool):
        raise ValueError("expected registered uint8 RGB atlases and boolean surface support")
    take = mask & (q != s).any(-1)
    return np.where(take[...,None], q, p)


def monotone_neutral_offer(parent, source_parent, proposed, support):
    """Three-way transplant of legacy *neutral pigment* offers. A one-level
    move in an old branch must not erase a stronger correction already in
    the current checkpoint. Abstain on overlap of opposing or chromatic edits.
    Fresh offers and previously untouched pixels still use full RGB proposals.
    """
    direct = bounded_offer(parent, source_parent, proposed, support)
    p, old, q = (np.asarray(t,dtype=np.int16) for t in (parent,source_parent,proposed))
    h, d = p-old, q-old
    overlap = support & (h != 0).any(-1) & (d != 0).any(-1)
    neutral = (np.ptp(h, axis=-1)==0) & (np.ptp(d, axis=-1)==0)
    before, proposed_move = h[...,0], d[...,0]
    extends = ((np.sign(before)==np.sign(proposed_move))
               & (np.abs(proposed_move)>np.abs(before)))
    abstain = overlap & ~(neutral & extends)
    direct[abstain] = parent[abstain]
    return direct
