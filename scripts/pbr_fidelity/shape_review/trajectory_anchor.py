"""A UV checkpoint is the authority across a denoising handoff.
Transport only subsequent *decoded model displacement*, not final-minus-VAE
again. Neither an identity update nor a codec round trip can erase a previously
approved edit. This operator proposes albedo; it never approves a candidate."""
import numpy as np
from decoder_proposer import residual_atlas
def after_handoff(parent,accepted,accepted_ids,proposable,ids,observations,decoded_pair):
    p=np.asarray(parent);q=np.asarray(accepted);mask=np.asarray(proposable);a=np.asarray(accepted_ids)
    if p.ndim!=3 or p.shape[0]!=p.shape[1] or p.shape[2]!=3 or q.shape!=p.shape or p.dtype!=np.float32 or q.dtype!=p.dtype or mask.shape!=p.shape[:2] or mask.dtype!=bool:raise ValueError('incompatible trajectory checkpoint')
    if not all(np.isfinite(v).all() and v.min()>=0 and v.max()<=1 for v in (p,q)):raise ValueError('invalid pigment')
    if a.ndim!=1 or not np.issubdtype(a.dtype,np.signedinteger) or (len(a) and not (a[0]>=0 and a[-1]<mask.size and np.all(a[1:]>a[:-1]))):raise ValueError('invalid accepted receivers')
    changed=np.flatnonzero(np.any(p!=q,axis=2))
    if not np.array_equal(changed,a):raise ValueError('previous pigment does not match accepted receivers')
    def deltas():
        for before,after in decoded_pair:
            b,e=map(np.asarray,(before,after))
            if b.shape!=e.shape or b.ndim!=3 or b.shape[-1]!=3 or not all(v.dtype==np.float32 and np.isfinite(v).all() and v.min()>=0 and v.max()<=1 for v in (b,e)):raise ValueError('invalid decoded clean pair')
            yield e-b
    trial,n=residual_atlas(q,ids,observations,deltas())
    trial[~mask]=q[~mask]
    return trial,n
