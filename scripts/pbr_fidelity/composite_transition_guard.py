"""Necessary post-render check for an experimental Paint proposal; NEVER a promotion.
Use counts measured on the reimported composite and parent. Selecting a source
offer and failing to observe its improvement in the composite means abstention.
This aggregate check cannot clear any region, material or independent QA gate.
"""
from pathlib import Path
from hashlib import sha256

CARDINAL = frozenset(('front','left','back','right'))
VIEWS = CARDINAL | {'top','bottom'}


def missing_evidence(rows, views):
    views = tuple(views)
    if (len(set(views)) != len(views) or not CARDINAL <= set(views) <= VIEWS
            or set(rows) != set(views)):
        raise ValueError('incomplete or unexpected real cameras')
    wins = {'entera': 0, 'parche': 0}
    reason = set()
    for view in views:
        if set(rows[view]) != set(wins):
            raise ValueError('missing a rendered scale')
        for crop in wins:
            # Do not let holdout rows choose an atlas, even indirectly.
            row = rows[view][crop]['ajuste']
            n, g, l = (row[k] for k in ('n','gana','pierde'))
            if (any(type(v) is not int or v < 0 for v in (n,g,l)) or g+l > n):
                raise ValueError('invalid visible denominator or crossing counts')
            if not n:
                reason.add('no_observations:'+view+'/'+crop)
            if l:
                reason.add('fit_regression:'+view+'/'+crop)
            wins[crop] += g
    reason.update('no_confirmed_gain:'+crop for crop,g in wins.items() if not g)
    return sorted(reason)


def review(rows, views, *, parent, expected_parent_sha256, candidate, rendered_candidate_sha256):
    parent, candidate = Path(parent), Path(candidate)
    if sha256(parent.read_bytes()).hexdigest() != expected_parent_sha256:
        raise ValueError('parent checkpoint mismatch')
    if sha256(candidate.read_bytes()).hexdigest() != rendered_candidate_sha256:
        raise ValueError('rendered proposal mismatch')
    reasons = missing_evidence(rows, views)
    # No re-export on abstention: UVs, MR, buffers, padding and metadata remain identical.
    return dict(status='retain_parent' if reasons else 'needs_region_and_holdout_review',
                retained_parent=str(parent) if reasons else None,
                promoted=False, reasons=reasons)
