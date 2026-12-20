from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import sys
p=Path(__file__).parent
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
def graph_fill(faces,uv,albedo,raw,conf,s=12):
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
 col=mean(albedo[y,x],c>=0); mat=mean(raw[y,x,1:3],good)
 anchor=np.bincount(I[good],minlength=N)>0
 ed=np.array([(k,lookup[q]) for k,(i,j) in enumerate(coords) for q in [(i+1,j),(i,j+1),(i+1,j-1)] if q in lookup])
 u,v=F[:,ed[:,0]].ravel(),F[:,ed[:,1]].ravel()
 dw=np.max(np.abs(col[u]-col[v]),axis=1)
 weights=np.where(dw<28,np.exp(-(dw/18)**2),0)
 A=coo_matrix((weights,(u,v)),shape=(N,N)).tocsr();A=A+A.T;A.eliminate_zeros()
 field=np.c_[mat,mat*mat,np.ones(N)]*anchor[:,None];mass=np.asarray(A.sum(1)).reshape(-1,1)
 for it in range(88):
  updated=(A@field)/np.maximum(mass,1e-8)
  field[~anchor]=updated[~anchor]
 meanM=field[:,:2]/np.maximum(1e-8,field[:,4:])
 std=np.sqrt(np.maximum(0,field[:,2:4]/np.maximum(1e-8,field[:,4:])-meanM**2))
 out=raw.copy()
 for fi,tri in enumerate(uv[faces]*(len(raw)-1)):
  lo=np.maximum(0,np.floor(tri.min(0)).astype(int));hi=np.minimum(len(raw)-1,np.ceil(tri.max(0)).astype(int))
  c=conf[lo[1]:hi[1]+1,lo[0]:hi[0]+1];yy,xx=np.where((c>=0)&(c<.64));xx+=lo[0];yy+=lo[1]
  if not len(xx):continue
  M=(tri[1:]-tri[0]).T
  if abs(np.linalg.det(M))<1e-8:continue
  bary=(np.stack([xx,yy],1)-tri[0])@np.linalg.inv(M).T;ok=(bary.min(1)>=0)&(bary.sum(1)<=1);xx,yy,bary=xx[ok],yy[ok],bary[ok]
  if not len(xx):continue
  ir=np.rint(s*bary).astype(int);ir[:,1]=np.minimum(ir[:,1],s-ir[:,0]);k=F[fi,ir[:,0]*(s+1)-ir[:,0]*(ir[:,0]-1)//2+ir[:,1]]
  gap=np.max(abs(raw[yy,xx,1:]-meanM[k]),axis=1)
  alpha=np.clip((field[k,4]-.48)/.25,0,1)*np.clip((18-std[k].max(1))/10,0,1)*np.clip((gap-12)/20,0,1)*np.clip((.64-conf[yy,xx])/.16,0,1)
  out[yy,xx,1:]=raw[yy,xx,1:]+alpha[:,None]*(meanM[k]-raw[yy,xx,1:])
 # Conservative veto: if current finish is already continuous to a visible
 # anchor with that finish, do not erase it. Vetoes can only REMOVE edits.
 edited=np.max(abs(out-raw),axis=2)>0
 for offset in [0,20]:
  if not edited.any():break
  bands=((raw[:,:,1:].astype(np.int32)+offset)//40)
  codes=bands[:,:,0]*9+bands[:,:,1]
  for code in np.unique(codes[edited]):
   match=(codes==code)&(conf>=0)
   lab,n=nd.label(match)
   supported=np.bincount(lab[match&(conf>=.64)],minlength=n+1)>0;supported[0]=False
   keep=edited&supported[lab];out[keep]=raw[keep];edited[keep]=False
 return np.uint8(np.rint(out).clip(0,255))
