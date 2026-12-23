"""A 3-D change in generated ALBEDO is shared by two registered views.
Two nuisance vectors are measured by running the same frozen network on two
same-pigment worlds. Only camera *differences* restrict their coefficients.
No guarantee for unknown real finishes: verify on physically held-out worlds.
"""
import numpy as np

def clip_polygon(poly,normal,bound):
    """Clip the 2-D feasible simplex by normal @ x <= bound."""
    n=np.asarray(normal,'d');p=np.asarray(poly,'d').reshape(-1,2)
    if not len(p):return p
    values=p@n-bound;out=[]
    for i,val in enumerate(values):
        j=(i+1)%len(p);a,b=p[i],p[j];w=values[j]
        if val<=1e-10:out.append(a)
        if (val>1e-10)!=(w>1e-10):
            t=np.clip(val/(val-w),0,1);out.append(a+t*(b-a))
    return np.array(out).reshape(-1,2)

def interval(y,nuisance,tolerance=3.):
    y,n=np.asarray(y,'d'),np.asarray(nuisance,'d')
    if y.shape!=(2,3) or n.shape!=(2,3,2) or not np.isfinite(y).all() or not np.isfinite(n).all() or not np.isfinite(tolerance) or tolerance<0:
        raise ValueError('require two measured neural albedos and two calibrated finish differences')
    p=np.array([[0.,0.],[1,0],[0,1]])
    dy=y[0]-y[1];N=n[0]-n[1]
    for dc,v in zip(dy,N):
        p=clip_polygon(p,v,dc+2*tolerance);p=clip_polygon(p,-v,-dc+2*tolerance)
        if not len(p):return None
    ans=[]
    for c in range(3):
        # Max/min of the two residuals is piecewise affine. Include intersections
        # of the equal-residual line with the feasible polygon, not just vertices.
        pts=np.concatenate([p,clip_polygon(p,N[c],dy[c])],axis=0)
        q=y[None,:,c]-pts@n[:,c,:].T
        ans.append([q.max(1).min()-tolerance-1e-7,q.min(1).max()+tolerance+1e-7])
    return np.array(ans)
