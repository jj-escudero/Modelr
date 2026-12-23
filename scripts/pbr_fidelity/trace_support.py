"""Measure which part of a paired guide ridge is supported by the receiving substrate.
Inputs are a camera-space centreline, reference, unlit recipient, finish and geometry validity.
Does not interpret a dark pixel on the stripe itself as a new material."""
import numpy as np
from scipy import ndimage as nd
from material_vote import sample

def frame(path):
 p=np.asarray(path,float)
 if len(p)<8 or not np.isfinite(p).all():return None
 s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
 if s[-1]<32:return None
 u=np.arange(int(s[-1])+1)
 c=nd.gaussian_filter1d(np.column_stack([np.interp(u,s,z) for z in p.T]),4.,axis=0,mode='nearest')
 unit=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-6)
 pad=min(36,max(10,len(c)//8));f,b=unit(c[4]-c[0]),unit(c[-1]-c[-5])
 c=np.vstack([c[0]+np.arange(-pad,0)[:,None]*f,c,c[-1]+np.arange(1,pad+1)[:,None]*b])
 tan=unit(np.gradient(c,axis=0));return c,np.column_stack([-tan[:,1],tan[:,0]]),pad

def support(path,guide,color,finish,valid):
 fr=frame(path)
 if fr is None:return
 c,n,pad=fr;mid=np.arange(len(c));core=(mid>.35*len(c))&(mid<.65*len(c))
 # Estimate the guide's physical pigment width relative to locally agreed shoulders.
 def read(im,d):
  xy=c[:,None]+n[:,None]*np.asarray(d)[None,:,None];return sample(im,xy[:,:,0],xy[:,:,1])
 d=np.arange(-21,22);g=read(guide,d);bg=np.median(g[:,[2,3,-4,-3]],axis=1);res=g-bg[:,None];res-=res.mean(2,keepdims=True)
 axis=np.median(res[core,20:23],axis=(0,1));signal=np.linalg.norm(axis)
 if signal<15:return
 amp=res@(axis/signal);w=np.sum(amp>np.maximum(10,.25*amp.max(1))[:,None],axis=1)
 span=float(np.clip(np.median(w[core])*.5+6,7,18));flanks=np.array([-span-1,-span,-span+1,span-1,span,span+1])
 ok=read(valid.astype('f')[...,None],np.r_[0,flanks])[...,0].min(1)>.98
 def state(im,finish=None):
  f=read(im,flanks).reshape(len(c),2,3,-1).mean(2);host=np.median(f[core],axis=(0,1))
  diff=abs(f-host).max(2);good=diff<40
  if finish is not None:
   m=read(finish,flanks).reshape(len(c),2,3,-1).mean(2)[...,1:];m0=np.median(m[core],axis=(0,1))
   good&=(abs(m-m0).max(2)<22)
  # A few tinted or low-confidence flank samples are not a physical end.
  # Closing is for end localisation only; never grant write permission across holes.
  supported=nd.binary_closing(good.all(1)&ok,structure=np.ones(11,bool))
  labs,num=nd.label(supported);ids,npts=np.unique(labs[core&supported],return_counts=True)
  if not len(ids) or npts.max()<core.sum()*.70:return
  keep=labs==ids[npts.argmax()];ix=np.flatnonzero(keep)
  return [int(ix[0]),int(ix[-1])],good
 a=state(guide);b=state(color,finish)
 if a is None or b is None:return
 # Do not silently interpret running out of valid camera samples as a measured material transition.
 def confirmed(idx,sign,good):
  ix=idx+sign*np.arange(1,13);ix=ix[(ix>=0)&(ix<len(ok))]
  if len(ix)<5:return False
  for side in range(2):
   witness=ok[ix]&~good[ix,side]
   if witness.sum()>=5 and nd.convolve1d(witness.astype(int),np.ones(3,int),mode='constant').max()>=3 and not (ok[ix]&good[ix,side]).sum()>2:return True
  return False
 edges=[dict(guide=a[0][i],recipient=b[0][i],confirmed=confirmed(a[0][i],s,a[1]) and confirmed(b[0][i],s,b[1])) for i,s in enumerate((-1,1))]
 return dict(c=c,n=n,edges=edges,span=span)
