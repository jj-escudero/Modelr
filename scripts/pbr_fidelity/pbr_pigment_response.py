"""Estimate a bounded multiplicative base-color edit from two scene-linear renders.
A scalar base-color change has one RGB direction; an unexplained perpendicular
residual must not be interpreted as pigment. This does not estimate lighting."""
import numpy as np


def pigment_step(target, nominal, perturbed, *, multiplier=.8, regularizer=.002, limit=.7):
    """Return relative step, sensitivity weight and fraction of explainable error.

    Render geometry, illuminants, MR, camera, sample pattern and exposure must
    be the same; the perturbed material multiplies linear base RGB by multiplier.
    None of the returned quantities should be used outside jointly visible pixels.
    """
    t,n,d=[np.asarray(a,dtype=np.float32) for a in (target,nominal,perturbed)]
    if (t.shape!=n.shape or n.shape!=d.shape or n.shape[-1:]!=(3,)
            or not (0<multiplier<1 and np.isfinite(regularizer) and regularizer>0
                    and np.isfinite(limit) and limit>0)):
        raise ValueError('incompatible RGB radiances or perturbation')
    if not all(np.isfinite(a).all() and (a>=0).all() for a in (t,n,d)):
        raise ValueError('expected finite nonnegative scene-linear radiance')
    jac=(n-d)/(1-multiplier)
    err=t-n; jj=(jac*jac).sum(-1); ee=(err*err).sum(-1); je=(err*jac).sum(-1)
    step=np.clip(je/(jj+regularizer),-limit,limit)
    reliability=jj/(jj+regularizer)
    explainable=np.divide(je*je,jj*ee,out=np.zeros_like(jj),where=(jj*ee)>1e-14)
    return step,reliability,explainable.clip(0,1)
