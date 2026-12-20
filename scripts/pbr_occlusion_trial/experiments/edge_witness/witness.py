"""Controlled multi-view corruption challenge using real mesh rasterizations, not inferred ground truth."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree
import sys
def consensus(mat,weight,quality,front):
 # Anchors vote by geometric quality, not by whether metal is bright or matte.
 clean=(quality>=.8)&(weight>1e-8)
 a=weight*clean
 # Test agreement on BOTH material channels, never choose a majority of occluded cameras.
 gap=np.max(abs(mat[:,:,None,:]-mat[:,None,:,:]),axis=3)
 support=((gap<=24)*a[:,None,:]).sum(2)
 winner=support.argmax(1); ix=np.arange(len(mat));good=support[ix,winner]>=.8*a.sum(1)
 ref=mat[ix,winner];bad=(np.max(abs(mat-ref[:,None,:]),axis=2)>24)&(quality<.8)
 veto=good[:,None]&bad&(a.sum(1)[:,None]>1e-8)
 # Independent witness from the nearer depth layer. Mere disagreement is insufficient.
 vec=front-ref[:,None,:]; diff=mat-ref[:,None,:]; denom=np.sum(vec**2,axis=2)
 frac=np.sum(diff*vec,axis=2)/np.maximum(denom,1)
 residual=np.max(abs(diff-frac[:,:,None]*vec),axis=2)
 veto &= (frac>.30)&(frac<1.17)&(residual<14)&(denom>28**2)&(front[:,:,0]>=0)
 return weight*(~veto)
def blend(v,w):return (v*w[:,:,None]).sum(1)/np.maximum(1e-12,w.sum(1)[:,None])
