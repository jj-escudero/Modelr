"""Candidate transfer for a pair-confirmed, geometry-registered groove or stripe.
Input maps: native 1024px guide/recipient, 512px line evidence and sparse projection.
Returns proposed atlas rows without writing; the caller owns conflict arbitration."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from material_vote import sample
from trace_support import support
def ease(t):
 t=np.clip(t,0,1);return t*t*(3-2*t)
def propose(path,g,im,m,ok,mask,obs,v,finish,camera_weight):
 if g.shape!=(1024,1024,3) or im.shape!=g.shape or m.shape!=g.shape or ok.shape!=g.shape[:2] or mask.shape!=(512,512):raise ValueError('Perfil: tamaños de captura incompatibles')
 if v.shape!=finish.shape or v.shape!=obs.shape or camera_weight<=0:raise ValueError('Perfil: observaciones incompatibles')
 r=support(path,g,im,m,ok)
 if not r or not all(e['confirmed'] for e in r['edges']):return np.array([],int),None,dict(texels=0,estado='soporte no confirmado')
 c,n=r['c'],r['n'];span=r['span'];G,H=np.array([[e['guide'],e['recipient']] for e in r['edges']]).T
 yo,xo,w=obs.T;xy=np.stack([yo,xo],1)*2+.5
 # Limit to existing change along this line: no automatic repaint of the rest of the model.
 seed=np.column_stack(np.where(mask>56))*2+.5
 # Dense seed fragments on another object cannot authorise painting away from the traced curve.
 seed=seed[cKDTree(c).query(seed)[0]<span]
 if not len(seed):return np.array([],int),None,dict(texels=0,estado="sin semillas")
 lo=c.min(0)-span*2;hi=c.max(0)+span*2;rr=np.flatnonzero((w>0)&((xy>lo)&(xy<hi)).all(1))
 ds,nearest=cKDTree(c).query(xy[rr]);rr=rr[ds<span*1.1];q=nearest[ds<span*1.1];vec=xy[rr]-c[q];u=q+(vec*np.gradient(c,axis=0)[q]).sum(1);t=(vec*n[q]).sum(1)
 core=np.arange(int(H[0]+.2*np.ptp(H)),int(H[1]-.2*np.ptp(H)))
 def at(im,c,n,t):
  pts=c+n*t[:,None];return sample(im,*pts.T)
 def profile(im):
  # Two independently measured shoulders; prohibit a mismatched shoulder from contributing.
  flank=np.stack([at(im,c,n,np.full(len(c),sign*span)) for sign in (-1,1)],axis=1)
  return nd.median_filter(flank,(7,1,1)),np.median(flank[core],axis=(0,1))
 def floor(pr,h,z,t):
  z=z.round().astype(int).clip(0,len(c)-1);s=pr[z];w=ease((t/span+1)/2);w=np.stack([1-w,w],axis=1)*ease((45-abs(s-h).max(2))/20)
  return (s*w[:,:,None]).sum(1)/w.sum(1).clip(1e-6)[:,None],w.sum(1)
 gprof,gh=profile(g);aprof,ah=profile(im);m0=np.median(at(m,c[core],n[core],np.zeros(len(core))),0)
 U=np.clip(np.interp(u,H,G),G[0]+2,G[1]-2);zc=np.column_stack([np.interp(U,np.arange(len(c)),ch) for ch in c.T]);zn=np.column_stack([np.interp(U,np.arange(len(c)),ch) for ch in n.T]);ref=at(g,zc,zn,t)
 bg,sg=floor(gprof,gh,U,t);bgA,sa=floor(aprof,ah,u,t)
 wt=ease((span*1.1-abs(t))/4)*ease((w[rr]/camera_weight)/.4)*ease((32-abs(finish[rr,1:]-m0[1:]).max(1))/16)
 # Observed geometry, donor support, and actual finish all required independently.
 # A shoulder can hit a sloped material edge long before the ridge itself.
 # Extend only up to a persistent centreline finish transition, measured independently.
 ends=H.astype(float).copy()
 along=abs(at(m,c,n,np.zeros(len(c)))[:,1:]-m0[1:]).max(1)
 for side,direction in enumerate((-1,1)):
  xs=H[side]+direction*np.arange(0,int(2.5*span));xs=xs[(xs>=0)&(xs<len(c))]
  off=along[xs]>35
  for h in range(len(xs)-4):
   if off[h:h+5].all():
    ends[side]=xs[h];break
 wt*=ease((u-ends[0]+2)/5)*ease((ends[1]+2-u)/5)*ease(sa/.4)*ease(sg/.4)*ease((span*2-cKDTree(seed).query(xy[rr])[0])/span)
 wt*=at(ok.astype('f')[...,None],xy[rr],np.zeros_like(xy[rr]),t)[:,0]
 from trace_deficit import deficit
 # Sample in camera coordinates at fixed spacing independently of atlas density.
 us=np.arange(H[0]+3,H[1]-2,3);tt=np.arange(-int(span),int(span)+1)
 L,K=len(us),len(tt);uu=np.repeat(us,K);tt=np.tile(tt,L)
 ix=np.clip(np.interp(uu,H,G),G[0]+2,G[1]-2)
 pc=np.column_stack([np.interp(ix,np.arange(len(c)),ch) for ch in c.T]);pn=np.column_stack([np.interp(ix,np.arange(len(c)),ch) for ch in n.T])
 baseA,sa0=floor(aprof,ah,uu,tt);baseG,sg0=floor(gprof,gh,ix,tt)
 observed=at(im,c[uu],n[uu],tt);target=baseA+at(g,pc,pn,tt)-baseG
 vv=at(ok.astype('f')[...,None],c[uu],n[uu],tt)[:,0]>.98
 vv&=(sa0>.5)&(sg0>.5)&(abs(at(m,c[uu],n[uu],tt)[:,1:]-m0[1:]).max(1)<16)
 vv&=cKDTree(seed).query(c[uu]+n[uu]*tt[:,None])[0]<span*1.5
 allowed,info=deficit(*(arr.reshape(L,K,3) for arr in (observed,target,baseA)),vv.reshape(L,K))
 if not allowed:
  return np.array([],int),None,dict(texels=0,estado='sin evidencia actual',**info)
 src=v[rr];dest=bgA+ref-bg;new=src+wt[:,None]*(dest-src)
 changed=np.any(src.round()!=new.clip(0,255).round(),axis=1)
 return rr[changed],new[changed],dict(texels=int(changed.sum()),estado='corregido',**info)
