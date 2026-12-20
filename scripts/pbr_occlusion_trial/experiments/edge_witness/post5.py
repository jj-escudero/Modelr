from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import sys
def visibility(w,ids):
 xyz=np.fromfile(w/'pos.bin',np.float32).reshape(-1,3)
 nrm=np.fromfile(w/'nrm.bin',np.float32).reshape(-1,3);nrm/=np.maximum(1e-8,np.linalg.norm(nrm,axis=1,keepdims=True))
 clear=np.zeros(len(ids),np.float32)
 for i in range(6):
  data=np.fromfile(w/f'view{i}.bin',np.float32).reshape(512,512,8);z=data[:,:,6];m=data[:,:,7]>0
  y,x=np.where(m);ix=np.arange(0,len(y),11);a=np.c_[data[y[ix],x[ix],:3],np.ones(len(ix))]
  coef=np.linalg.lstsq(a,np.c_[y[ix],x[ix],z[y[ix],x[ix]]],rcond=None)[0].astype('f')
  q=xyz@coef[:3]+coef[3];yp,xp=np.clip(np.rint(q[:,:2]),0,511).astype(int).T
  jump=(np.maximum.reduce([np.roll(z,d,axis=k)-z for d in [-1,1] for k in [0,1]])>.015)&m
  away=nd.distance_transform_edt(~(jump|~m))
  facing=np.maximum(0,-nrm@coef[:3,2]);vis=m[yp,xp]&(abs(z[yp,xp]-q[:,2])<.009)
  clear=np.maximum(clear,vis*facing*np.clip(away[yp,xp]/6,0,1))
 return clear
def graph_fill(pix,faces,uv,albedo,raw,conf,s=12,color_pass=False):
 channels=slice(None) if color_pass else slice(1,3)
 C=3 if color_pass else 2
 # Barycentric lattice; only nodes sharing mesh vertex/edge IDs are welded.
 coords=[(i,j) for i in range(s+1) for j in range(s+1-i)]
 lookup={v:k for k,v in enumerate(coords)}
 ij=np.array(coords);b=np.c_[s-ij.sum(1),ij]/s;L=len(b)
 keys=[];node={};F=[]
 for fi,f in enumerate(faces):
  row=[]
  for i,j in coords:
   ws=(s-i-j,i,j);pairs=tuple(sorted((int(v),w) for v,w in zip(f,ws) if w))
   key=pairs if len(pairs)<3 else (fi,i,j,'inside')
   if key not in node:node[key]=len(node)
   row.append(node[key])
  F.append(row)
 F=np.array(F);N=len(node)
 xy=np.clip(np.rint(np.einsum('lc,fcd->fld',b,uv[faces])*(len(raw)-1)).astype(int),0,len(raw)-1)
 x,y=xy.reshape(-1,2).T;I=F.ravel()
 # Interior samples at UV seams may round onto gutter: no confidence there.
 c=conf[y,x];good=c>.64;deg=np.bincount(I,minlength=N)
 def mean(v,mask):
  return np.stack([np.bincount(I[mask],weights=z[mask],minlength=N) for z in v.T],axis=1)/np.maximum(1,np.bincount(I[mask],minlength=N))[:,None]
 col=mean(albedo[y,x],c>=0); mat=mean(raw[y,x,channels],good)
 anchor=np.bincount(I[good],minlength=N)>0
 ed=np.array([(k,lookup[q]) for k,(i,j) in enumerate(coords) for q in [(i+1,j),(i,j+1),(i+1,j-1)] if q in lookup])
 u,v=F[:,ed[:,0]].ravel(),F[:,ed[:,1]].ravel()
 dw=np.max(np.abs(col[u]-col[v]),axis=1)
 # Do not freeze a generated false color boundary. Color can block propagation only
 # insofar as the endpoint colors are backed by good geometry.
 strength=anchor[u]&anchor[v]
 weights=np.where(strength,np.where(dw<28,np.exp(-(dw/18)**2),0),1.)
 A=coo_matrix((weights,(u,v)),shape=(N,N)).tocsr();A=A+A.T;A.eliminate_zeros()
 from scipy.sparse import diags
 from scipy.sparse.linalg import factorized
 from sklearn.cluster import MiniBatchKMeans
 _,group=connected_components(A,directed=False)
 supported=np.bincount(group,weights=anchor,minlength=group.max()+1)[group]>0
 unknown=np.flatnonzero(supported & ~anchor);bd=np.flatnonzero(anchor)
 if len(unknown):
  L=(diags(mass0:=np.asarray(A.sum(1)).reshape(-1))-A).tocsr()
  solve=factorized(L[unknown,:][:,unknown].tocsc());rhs=A[unknown,:][:,bd]
 if not len(bd):return np.uint8(raw)
 # Learn finish families from visible observations, not the character's colors.
 rng=np.random.default_rng(907);train=mat[bd[::max(1,len(bd)//32000)]]
 k=min(12,len(np.unique(np.rint(train/15),axis=0)))
 if k<2: labels=np.zeros(len(mat),int)
 else:labels=MiniBatchKMeans(n_clusters=k,n_init=3,random_state=907).fit(train).predict(mat)
 P=np.zeros((N,k),np.float32);support=np.zeros((N,k,C),np.float32)
 chrom=np.zeros((N,k,3),np.float32)
 for cid in range(k):
  q=(labels[bd]==cid).astype('f');data=np.c_[q,mat[bd]*q[:,None],col[bd]*q[:,None]]
  res=np.zeros((N,1+C+3),np.float32);res[bd]=data
  if len(unknown):res[unknown]=solve(rhs@data)
  P[:,cid]=res[:,0];support[:,cid]=res[:,1:1+C];chrom[:,cid]=res[:,1+C:]
 out=raw.copy()
 for fi,tri in enumerate(uv[faces]*(len(raw)-1)):
  lo=np.maximum(0,np.floor(tri.min(0)).astype(int));hi=np.minimum(len(raw)-1,np.ceil(tri.max(0)).astype(int))
  c=conf[lo[1]:hi[1]+1,lo[0]:hi[0]+1];yy,xx=np.where((c>=0)&(c<.64));xx+=lo[0];yy+=lo[1]
  if not len(xx):continue
  M=(tri[1:]-tri[0]).T
  if abs(np.linalg.det(M))<1e-8:continue
  bary=(np.stack([xx,yy],1)-tri[0])@np.linalg.inv(M).T;ok=(bary.min(1)>=0)&(bary.sum(1)<=1);xx,yy,bary=xx[ok],yy[ok],bary[ok]
  if not len(xx):continue
  # Barycentric interpolation on a subdivided triangle (avoid a nearest-node seam).
  pts=np.clip(s*bary,0,s);ii=np.floor(pts[:,0]).astype(int);jj=np.floor(pts[:,1]).astype(int)
  uu=pts[:,0]-ii;vv=pts[:,1]-jj;up=uu+vv<=1
  def node(i,j):
   i=np.clip(i,0,s);j=np.clip(j,0,s-i)
   return F[fi,i*(s+1)-i*(i-1)//2+j]
  aa=np.where(up,node(ii,jj),node(ii+1,jj+1));bb=node(ii+1,jj);cc=node(ii,jj+1)
  wa=np.where(up,1-uu-vv,uu+vv-1);wb=np.where(up,uu,1-vv);wc=1-wa-wb
  # Interpolate posteriors across the actual triangle.
  def interp(m):
   ext=(slice(None),)+(None,)*(m.ndim-1)
   return m[aa]*wa[ext]+m[bb]*wb[ext]+m[cc]*wc[ext]
  prior=np.maximum(0,interp(P));mass=prior.sum(1)
  avg=interp(support)/np.maximum(1e-8,prior[:,:,None]);palette=interp(chrom)/np.maximum(1e-8,prior[:,:,None])
  target=albedo[yy,xx]
  cd=np.max(abs(palette-target[:,None]),axis=2)
  wi=prior*(.08+.92*np.exp(-(cd/24)**2))
  winner=wi.argmax(1);lines=np.arange(len(wi));mu=avg[lines,winner]
  # Nearby finishes that are indistinguishable as PBR parameters can vote together.
  distance=np.max(abs(avg-mu[:,None]),axis=2);near=distance<=26
  agreement=(wi*near).sum(1)/np.maximum(1e-8,wi.sum(1))
  gap=np.max(abs(raw[yy,xx,channels]-mu),axis=1)
  alpha=(mass>.98)*np.clip((agreement-.74)/.16,0,1)*np.clip((gap-10)/20,0,1)*np.clip((.64-conf[yy,xx])/.16,0,1)
  out[yy,xx,channels]=raw[yy,xx,channels]+alpha[:,None]*(mu-raw[yy,xx,channels])
 # Conservative veto: if current finish is already continuous to a visible
 # anchor with that finish, do not erase it. Vetoes can only REMOVE edits.
 edited=np.max(abs(out-raw),axis=2)>0
 for offset in [0,20]:
  if not edited.any():break
  bands=((raw[:,:,channels].astype(np.int32)+offset)//40)
  codes=bands[:,:,0]*9+bands[:,:,1]
  if color_pass:codes=codes*9+bands[:,:,2]
  for code in np.unique(codes[edited]):
   match=(codes==code)&(conf>=0)
   lab,n=nd.label(match)
   supported=np.bincount(lab[match&(conf>=.64)],minlength=n+1)>0;supported[0]=False
   keep=edited&supported[lab];out[keep]=raw[keep];edited[keep]=False
 return np.uint8(np.rint(out).clip(0,255))
