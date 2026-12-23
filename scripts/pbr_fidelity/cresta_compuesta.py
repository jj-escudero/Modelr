"""Experimental evidence against ridges introduced by compositing.
Input arrays are scalar, aligned, already low-passed at the viewing scale.
Compares ridge polarity with the real guide AND both source Paints; scores
do not by themselves authorize a texture edit or infer geometric relief."""
import numpy as np
from scipy import ndimage as nd
def riesgo(valores,radio):
    if len(valores)!=5:raise ValueError('Se requieren guía, dos fuentes y dos candidatos')
    vals=[np.asarray(z,dtype='f') for z in valores]
    g=vals[0]
    if (g.ndim!=2 or any(v.shape!=g.shape or not np.isfinite(v).all() for v in vals)
        or not isinstance(radio,(int,np.integer)) or radio<1 or 2*radio+5>=min(g.shape)):
        raise ValueError('Huellas incompatibles')
    pos=np.zeros(g.shape,'f');neg=pos.copy()
    for dy,dx in [(0,radio),(radio,0),(round(.7*radio),round(.7*radio)),(round(.7*radio),-round(.7*radio))]:
        f=[v-(np.roll(v,(dy,dx),(0,1))+np.roll(v,(-dy,-dx),(0,1)))*.5 for v in vals]
        lo=np.minimum.reduce([nd.minimum_filter(v,5) for v in f[:3]]).clip(max=0)
        hi=np.maximum.reduce([nd.maximum_filter(v,5) for v in f[:3]]).clip(min=0)
        s,t=[np.maximum(q-hi,lo-q).clip(0,255) for q in f[-2:]]
        pos=np.maximum(pos,s-t);neg=np.maximum(neg,t-s)
    # No support at a rolled boundary or its tolerance window.
    for a in (pos,neg):
        m=radio+2;a[:m]=0;a[-m:]=0;a[:,:m]=0;a[:,-m:]=0
    return pos,neg
