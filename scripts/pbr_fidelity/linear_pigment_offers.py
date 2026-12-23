"""Experimental causal split of an already generated RGB atlas hypothesis.
'Color' preserves linear Rec.709 luminance; 'value' preserves the previous
linear RGB ratios. These are pigment hypotheses, not a BRDF decomposition."""
import numpy as np


def separate(parent, proposal):
    p,q=map(np.asarray,(parent,proposal))
    if p.shape!=q.shape or p.ndim!=3 or p.shape[-1]!=3 or p.dtype!=np.uint8 or q.dtype!=np.uint8:
        raise ValueError("two registered uint8 RGB atlases required")
    changed=np.any(p!=q,axis=2);rgb0=p[changed].astype('f')/255;rgb1=q[changed].astype('f')/255
    linear=lambda v:np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
    encode=lambda v:np.rint(255*np.where(v<=.0031308,12.92*v,1.055*np.maximum(v,0.)**(1/2.4)-.055)).clip(0,255).astype('B')
    x,y=linear(rgb0),linear(rgb1);luma=np.array([.2126,.7152,.0722],'f')
    a,b=x@luma,y@luma
    # Out-of-gamut or undefined chromaticities abstain instead of making a
    # second change by channel clipping. Full RGB remains a separate offer.
    color=y*(a/b.clip(1e-8))[:,None];value=x*(b/a.clip(1e-8))[:,None]
    safe_color=(b>1e-8)&(color.max(1)<=1+1e-6);safe_value=(a>1e-8)&(value.max(1)<=1+1e-6)
    def put(z,s):
        out=p.copy();v=p[changed].copy();v[s]=encode(z[s]);out[changed]=v;return out
    return put(color,safe_color),put(value,safe_value),dict(changed=int(changed.sum()),color_abstained=int((~safe_color).sum()),value_abstained=int((~safe_value).sum()))
