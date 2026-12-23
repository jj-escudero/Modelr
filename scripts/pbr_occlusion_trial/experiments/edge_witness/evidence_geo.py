from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
def compatible_edits(a,b):
 # Agreement on the proposed colour is insufficient: moving two different old
 # materials to that colour can involve opposite corrections. Do not propagate
 # support across such a boundary. Magnitude may taper at the edge of a stain.
 norm=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
 return (norm>0)&((a*b).sum(axis=-1)>.65*norm)

def gate(work,obsdir,sheet,orig,proposal,mode='mr',*,coherent_paths=False,diagnostics=None):
 rd=lambda f: np.array(Image.open(f).convert('RGB')).astype('f')
 idx=np.fromfile(work/'index.bin',np.int32)
 old=rd(orig);new=rd(proposal);side=sheet.height
 if mode=='mr':
  used=slice(1,3)
 else:used=slice(None)
 origvals=old.reshape(-1,3)[idx,used];vals=new.reshape(-1,3)[idx,used]
 change=np.max(abs(origvals-vals),axis=1)
 maxw=np.zeros(len(idx),'f');yes=maxw.copy();clear=maxw.copy()
 for cam,im in enumerate(np.split(np.array(sheet.convert('RGB')).astype('f'),6,axis=1)):
  data=np.fromfile(work/f'view{cam}.bin','f').reshape(side,side,8);z=data[:,:,6];m=data[:,:,7]>0
  y,x,w=np.fromfile(obsdir/f'obs{cam}.bin','f').reshape(-1,3).T
  yp=np.clip(np.rint(y).astype(int),0,side-1);xp=np.clip(np.rint(x).astype(int),0,side-1)
  yy,xx=np.indices(m.shape);peak=z.copy();fy=yy.copy();fx=xx.copy()
  for dy,dx in [(0,1),(0,-1),(-1,0),(1,0),(-1,1),(1,-1),(-1,-1),(1,1)]:
   oy=np.clip(yy+dy,0,side-1);ox=np.clip(xx+dx,0,side-1);take=m[oy,ox]&(z[oy,ox]>peak)
   peak=np.where(take,z[oy,ox],peak);fy=np.where(take,oy,fy);fx=np.where(take,ox,fx)
  cliff=m&(peak-z>.024)
  dist,ix=nd.distance_transform_edt(~cliff,return_indices=True)
  ey,ex=ix;d=dist[yp,xp]
  at_risk=(d<=6)&(peak[ey,ex][yp,xp]-z[yp,xp]>.032)&(abs(z[ey,ex][yp,xp]-z[yp,xp])<.045)
  obs=im[yp,xp,used]
  fg=im[fy[ey,ex][yp,xp],fx[ey,ex][yp,xp],used]
  v=fg-vals;err=obs-vals;den=np.sum(v*v,axis=1);mix=np.sum(err*v,axis=1)/np.maximum(den,1)
  residual=np.max(abs(err-mix[:,None]*v),axis=1)
  support=at_risk&(mix>.2)&(mix<1.4)&(residual<22)&(den>20**2)
  yes+=support*w;maxw+=w;clear+=(d>7)*(nd.distance_transform_edt(m)[yp,xp]>2)*(np.max(abs(origvals-obs),axis=1)<16)*w
 # Change requires a dominant physical edge witness. Unseen locations can inherit evidence
 # only along a short path of neighboring surface texels with the same proposed correction.
 seed=(yes>.33*maxw)&(clear<.55*maxw)&(change>3)
 potential=(change>3)&(clear<.55*maxw+1e-10)
 n=len(old);S=np.zeros(n*n,bool);P=S.copy();S[idx]=seed;P[idx]=potential
 S=S.reshape(n,n);P=P.reshape(n,n)
 xyz=np.zeros((n*n,3),'f');xyz[idx]=np.fromfile(work/'pos.bin','f').reshape(-1,3);xyz=xyz.reshape(n,n,3)
 edits=(new[:,:,used]-old[:,:,used]) if coherent_paths else None
 links=[]
 for axis in (0,1):
  l=[slice(None)]*2;r=l.copy();l[axis]=slice(None,-1);r[axis]=slice(1,None);l,r=tuple(l),tuple(r)
  good=P[l]&P[r];d=np.linalg.norm(xyz[l]-xyz[r],axis=-1);links.append((l,r,good&(d<.006)))
 # The scope of a verified repair is a physical distance on the surface, not
 # a number of UV pixels. Paths cannot traverse unobserved background or an
 # incompatible corrected finish. The Dijkstra domain contains only proposed edits.
 from scipy.sparse import coo_matrix
 from scipy.sparse.csgraph import dijkstra
 flat=np.flatnonzero(P);N=len(flat)
 if N and S.any():
  key=np.full(P.shape,-1,np.int32);key.ravel()[flat]=np.arange(N)
  rr=[];cc=[];dd=[]
  for l,r,link in links:
   dnew=np.max(abs(new[l][:,:,used]-new[r][:,:,used]),axis=2)
   link=link&(dnew<=24)
   if coherent_paths:link &= compatible_edits(edits[l],edits[r])
   if not link.any():continue
   a=key[l][link];b=key[r][link]
   d=np.maximum(np.linalg.norm(xyz[l][link]-xyz[r][link],axis=1),1e-6)
   rr.extend([a,b]);cc.extend([b,a]);dd.extend([d,d])
  if rr:
   A=coo_matrix((np.concatenate(dd),(np.concatenate(rr),np.concatenate(cc))),shape=(N,N)).tocsr()
   if coherent_paths:
    dist,_,source=dijkstra(A,indices=key[S],min_only=True,limit=.03,return_predecessors=True)
    reached=np.isfinite(dist);i=np.flatnonzero(reached);vectors=edits.reshape(n*n,-1)[flat]
    # The source of a connected path must also agree; local comparisons alone
    # permit arbitrarily large rotations through a chain of small changes.
    reached[i]&=compatible_edits(vectors[i],vectors[source[i]])
    S.ravel()[flat]=reached
   else:
    dist=dijkstra(A,indices=key[S],min_only=True,limit=.03)
    S.ravel()[flat]=np.isfinite(dist)
 if diagnostics is not None:
  diagnostics.update(seed=seed.copy(),accepted=S.ravel()[idx].copy())
 out=old.copy();out[S]=new[S]
 return Image.fromarray(out.astype(np.uint8)),(int(seed.sum()),int(S.sum()))
