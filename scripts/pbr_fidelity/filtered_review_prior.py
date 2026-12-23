"""Experimental registered albedo projection. On continuously visible chart
interiors, integrate the sRGB texture in linear light over a screen pixel.
Keep existing prior pixels at discontinuities and on background. No RGB from
a reference image, learned donor, or anatomical coordinates is an input."""
import numpy as np
from scipy import ndimage as nd
from pixel_area_uv import taps
def project(atlas,uv,visible,old,*,width):
    A=np.asarray(atlas);uv=np.asarray(uv);m=np.asarray(visible,bool);old=np.asarray(old)
    if A.ndim!=3 or A.shape[2]!=3 or A.dtype!=np.uint8 or old.dtype!=np.uint8 or old.shape!=(*m.shape,3) or uv.shape!=(*m.shape,2) or not np.isfinite(uv[m]).all() or not (0<width<=2):raise ValueError("invalid registered albedo view")
    # Map top-left UV convention to actual texel centers, never interpolate
    # across a chart break or an invalid footprint.
    uv=np.where(m[...,None],uv,0)
    safe=(nd.distance_transform_edt(m)>4)&((nd.maximum_filter(uv,(3,3,1))-nd.minimum_filter(uv,(3,3,1))).max(2)<.016)
    safe[[0,-1]]=False;safe[:,[0,-1]]=False
    y,x=np.where(safe);out=old.copy();scale=np.array([A.shape[1],A.shape[0]])
    a=A.reshape(-1,3).astype('f')/255;a=np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
    for i in range(0,len(y),16000):
        Y,X=y[i:i+16000],x[i:i+16000];q=uv[Y,X]*scale-.5
        u=(uv[Y,X+1]-uv[Y,X-1])*scale/2;v=(uv[Y+1,X]-uv[Y-1,X])*scale/2
        l=np.zeros((len(Y),3),float)
        for ii,w in taps(q,u,v,A.shape[:2],width=width,samples=4):l+=(a[ii]*w[...,None]).sum(1)
        out[Y,X]=np.rint(255*np.where(l<=.0031308,12.92*l,1.055*l**(1/2.4)-.055)).clip(0,255).astype('B')
    return out,safe
