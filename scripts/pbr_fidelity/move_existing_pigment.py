"""Experimental, bounded spatial proposal. Guide colors are never sampled into
the output pigment: they affect only displacements of the previous neural edit."""
import numpy as np
from scipy import ndimage as nd


def displacements(parent, offered, guide, visible, scale):
    p,b,g=[np.asarray(z,'f') for z in (parent,offered,guide)];m=np.asarray(visible)
    if not (p.ndim==2 and p.shape==b.shape==g.shape==m.shape and m.dtype==bool and np.isfinite([p,b,g]).all() and scale>=1):raise ValueError('incompatible images')
    gauss=nd.gaussian_filter
    Y,X=np.indices(p.shape); train=(X//5+Y//5)%2==0
    safe=nd.distance_transform_edt(np.pad(m,1))[1:-1,1:-1]>2.5*scale
    def band(z):return gauss(z,.55*scale)-gauss(z,2.4*scale)
    edit=band(b-p); residual=band(g-b);dy,dx=np.gradient(edit)
    # Downweight unrelated large residuals: the proposal can move an existing
    # edge, not introduce an arbitrary color or create an absent stroke.
    weight=(safe&train)*np.minimum(1,8/np.maximum(abs(residual),1))
    pool=lambda z:gauss(weight*z,2.4*scale)
    yy=pool(dy*dy)+.09;xx=pool(dx*dx)+.09;xy=pool(dx*dy)
    by=pool(residual*dy);bx=pool(residual*dx);det=yy*xx-xy*xy
    v=np.stack([(xx*by-xy*bx)/det,(yy*bx-xy*by)/det]);v*=np.minimum(1,scale/np.maximum(.001,np.linalg.norm(v,axis=0)))
    # Smooth taper near visibility boundaries and cap shear to avoid folds.
    v*=np.clip((nd.distance_transform_edt(np.pad(safe,1))[1:-1,1:-1]-1)/scale,0,1)
    a,c=np.gradient(v[0]);d,e=np.gradient(v[1])
    v/=max(1,float(np.max(np.sqrt(a*a+c*c+d*d+e*e)))/.55)
    return v, safe&~train

def resample(edit,flow,allowed):
    z=np.asarray(edit);v=np.asarray(flow);m=np.asarray(allowed)
    if z.ndim!=3 or v.shape!=(2,*z.shape[:2]) or m.shape!=z.shape[:2] or m.dtype!=bool:raise ValueError('incompatible flow')
    coords=np.indices(m.shape,dtype='f')+v
    out=np.stack([nd.map_coordinates(ch,coords,order=1,mode='nearest') for ch in z.transpose(2,0,1)],-1)
    return np.where(m[...,None],out,z)
