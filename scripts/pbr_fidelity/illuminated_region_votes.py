"""Experimental, pure regional decision for an incremental PBR review.

Inputs are *paired* render/reference observations on the same visible surface.
The two disjoint spatial blocks in a camera are cross-checks, not extra cameras.
This is not a global texture quality score or a production Paint default.
"""
import numpy as np


def _evidence(votes, steps):
    """[camera, block, offer, amplitude, statistic, region] -> offer/amplitude id.
    -1 keeps the parent. Statistic order: visible, better, worse, sum of clipped
    signed RGB-error reductions, sum of clipped signed detail-error reductions.
    """
    votes = np.asarray(votes)
    steps = np.asarray(steps, dtype=float)
    if (votes.ndim != 6 or votes.shape[1] != 2 or votes.shape[4] != 5
            or steps.shape != (votes.shape[3],) or not steps.size
            or not np.all(np.isfinite(votes)) or not np.all(np.isfinite(steps))
            or not np.all((0 < steps) & (steps <= 1))):
        raise ValueError("invalid paired regional evidence")
    count, win, loss, mag, detail = np.moveaxis(votes, 4, 0)
    if (np.any(votes[..., :3, :] < 0) or np.any(win + loss > count)
            or np.any(votes[..., :3, :] % 1)
            or np.any((count == 0) & ((mag != 0) | (detail != 0)))):
        raise ValueError("inconsistent observation counts")
    den = count.clip(1)
    avg, fine, net = mag / den, detail / den, (win - loss) / den
    seen = count >= 4
    utility = .5 * avg + fine
    good = seen & (utility > .25) & (avg >= 0) & ((net > .03) | (fine > .6))
    dissent = seen & ((net < -.03) | (avg < -.25) | (fine < -.35))
    veto = dissent.any((0, 1))
    score = np.where(seen, utility, 0).sum((0, 1)) / seen.sum((0, 1)).clip(1)
    score[(~good.all(1).any(0)) | veto] = -np.inf
    score -= steps[None, :, None] * .20
    return score, seen, good, dissent


def camera_evidence(votes, steps):
    """Camera-indexed masks for each action/region. Two blocks of one
    photograph are one witness; a measurable loss in either block can veto."""
    _, seen, good, dissent = _evidence(votes, steps)
    return dict(observed=seen.any(1), paired=seen.all(1),
                supports=good.all(1), vetoes=dissent.any(1))


def decide(votes, steps):
    """Select an action or return -1 for the parent."""
    score, _, _, _ = _evidence(votes, steps)
    flat = score.reshape(-1, score.shape[-1])
    return np.where(flat.max(0) > 0, flat.argmax(0), -1)


def single_region_footprint(labels, changed, supported, weights, minimum=.35):
    """Four bilinear contributors. Unedited corners are the parent and don't
    create competing region IDs. Reject unknown edits or competing owners.
    This attributes the center ray only, not Cycles' entire pixel filter."""
    labels, changed, supported, weights = map(np.asarray, (labels, changed, supported, weights))
    if (labels.ndim < 1 or labels.shape[0] != 4
            or any(t.shape != labels.shape for t in (changed,supported,weights))
            or not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.allclose(weights.sum(0), 1.) or not 0 < minimum <= 1):
        raise ValueError("invalid bilinear footprint")
    live = changed & (weights > 0)
    owner = np.where(live,labels,0).max(0)
    coherent = (~live | (supported & (labels == owner))).all(0)
    return np.where((owner > 0) & coherent & ((weights*live).sum(0) >= minimum), owner, 0)


def decide_against_shared(parent_votes, shared_votes, steps):
    """Offer zero is the physically rendered common component. An incremental
    offer must beat both it and the parent. Keep raw observed coverage intact."""
    parent = np.asarray(parent_votes)
    shared = np.asarray(shared_votes)
    if parent.shape != shared.shape:
        raise ValueError("unpaired candidates or observations")
    decide(parent, steps)  # validate all parent evidence before filtering
    eligible = np.ones((parent.shape[2], len(steps), parent.shape[-1]), bool)
    for i in range(1, parent.shape[2]):
        for t, amplitude in enumerate(steps):
            eligible[i,t] = decide(shared[:,:,i:i+1,t:t+1], [amplitude]) >= 0
    masked = np.where(eligible[None,None,:,:,None,:], parent, 0)
    return decide(masked, steps), eligible
