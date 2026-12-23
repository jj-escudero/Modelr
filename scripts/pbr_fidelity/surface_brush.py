"""Surface-local material continuity brush. Artist selects the reported seam; no anatomical detection.
One mesh-normalised radius, no global material shifts, no reference projection."""
from pathlib import Path
import numpy as np,json,sys
from scipy.spatial import cKDTree
from scipy import ndimage as nd
from PIL import Image
from oblique import raster
from material_vote import rgb
def apply(job,base,mr,donor,donormesh,protect,config,out):
 if (job/'mesh.tmesh').read_bytes()!=donormesh.read_bytes():raise ValueError('Malla/UV incompatibles')
 out.mkdir(exist_ok=False);s=json.loads(config.read_text());cam=raster(job/'mesh.tmesh',*s['camara'])
 idx=np.fromfile(job/'index.bin','i4');ids=np.full(2048**2,-1,'i');ids[idx]=np.arange(len(idx))
 pos=np.fromfile(job/'pos.bin','f').reshape(-1,3);pos/=np.linalg.norm(pos.max(0)-pos.min(0));n=np.fromfile(job/'nrm.bin','f').reshape(-1,3)
 uv=(cam[0][...,:2]*2047).round().astype(int);view=ids[uv[...,1]*2048+uv[...,0]];seed=[]
 for line in s['trazos_xy']:
  for a,b in zip(line,line[1:]):
   for x,y in np.linspace(a,b,1+int(np.linalg.norm(np.subtract(a,b))*2)).round().astype(int):
    if cam[1][y,x] and view[y,x]>=0:seed.append(view[y,x])
 if not seed:raise ValueError('El trazo no alcanza ninguna superficie visible')
 seed=np.unique(seed);R=s['radio_fraccion_diagonal'];tree=cKDTree(pos[seed]);dist,near=tree.query(pos,k=1,workers=3)
 raw=rgb(base);A=raw.reshape(-1,3)[idx];B=rgb(donor).reshape(-1,3)[idx];F=rgb(mr).reshape(-1,3)[idx,1:]
 pinned=np.asarray(Image.open(protect),dtype=bool).ravel()[idx]
 # History pins protect earlier repairs only when caller supplies an explicit protection mask (unchanged output outside brush).
 region=np.flatnonzero((dist<R)&(~pinned)&((n*n[seed[near]]).sum(1)>.25))
 support=np.flatnonzero(dist<R*2.7)[::6];st=cKDTree(pos[support]);delta=np.zeros_like(A)
 if len(support)<24:raise ValueError("Apoyo local insuficiente")
 for start in range(0,len(region),900):
  rr=region[start:start+900];ds,nb=st.query(pos[rr],k=min(len(support),192),workers=2);nb=support[nb]
  # Lift the stencil sampling scale beyond nearest UV texels with a second sparse physical lattice.
  if start==0:
   sp=support[::12];st2=cKDTree(pos[sp])
  de,nt=st2.query(pos[rr],k=min(len(sp),128));ds=np.column_stack([ds,de]);nb=np.column_stack([nb,sp[nt]])
  sim=(n[rr,None]*n[nb]).sum(2);dc=abs(B[rr,None]-B[nb]).mean(2);df=abs(F[rr,None]-F[nb]).max(2)
  w=np.exp(-((ds/(R*.55))**2)-((dc/32)**2)-((df/20)**2))*np.clip((sim-.45)/.45,0,1)
  w[:,:-nt.shape[1]]/=12
  avg=lambda arr,wt:np.einsum('rk,rkc->rc',wt,arr[nb])/wt.sum(1).clip(1e-8)[:,None]
  mu=avg(A,w);fine=w*np.exp(-(ds/.0017)**2);detail=(A[rr]-avg(A,fine)).clip(-6,6)
  # Smooth the low band only; do not generate flat colour in the fine band.
  t=np.clip(1-dist[rr]/R,0,1);fall=t*t*(3-2*t);confidence=np.clip(w.sum(1)/4,0,1)
  delta[rr]=(mu+detail-A[rr])*fall[:,None]*confidence[:,None]
 raw.reshape(-1,3)[idx]=np.clip(A+delta,0,255);saved=raw.round().astype('B')
 Image.fromarray(saved).save(out/'albedo.png');(out/'informe.json').write_text(json.dumps(dict(semillas=len(seed),candidatos=len(region),cambiados=int(np.any(saved.reshape(-1,3)[idx]!=A,1).sum())),indent=2))
def weld(job,base,mr,config,lock,out):
 out.mkdir(exist_ok=False);s=json.loads(config.read_text());cam=raster(job/'mesh.tmesh',*s['camara']);words=np.fromfile(job/'mesh.tmesh','<u4');nv,nf=map(int,words[:2]);p=words[2:2+nv*3].view('f').reshape(-1,3)
 p=p[:,[0,2,1]]*[-1,1,-1];p-=(p.max(0)+p.min(0))/2;p*=.575/np.linalg.norm(p,axis=1).max()
 uv=words[2+nv*6:2+nv*8].view('f').reshape(-1,2)*2047;n=words[2+nv*3:2+nv*6].view('f').reshape(-1,3);faces=words[2+nv*8:].reshape(-1,3);L=np.linalg.norm(p.max(0)-p.min(0));idx=np.fromfile(job/'index.bin','i4');pos=np.fromfile(job/'pos.bin','f').reshape(-1,3)
 ids=np.full(2048**2,-1,'i');ids[idx]=np.arange(len(idx));xy=(cam[0][...,:2]*2047).round().astype(int);view=ids[xy[...,1]*2048+xy[...,0]];seed=[]
 for line in s['trazos_xy']:
  for a,b in zip(line,line[1:]):
   for x,y in np.linspace(a,b,1+int(np.linalg.norm(np.subtract(a,b))*2)).round().astype(int):
    if cam[1][y,x] and view[y,x]>=0:seed.append(view[y,x])
 tree=cKDTree(pos[np.unique(seed)]);R=s['radio_fraccion_diagonal']*L
 _,vp=np.unique(np.round(p,6),axis=0,return_inverse=True);edges={}
 for tri in faces:
  for i in range(3):
   a,b,c=tri[[i,(i+1)%3,(i+2)%3]];a,b=(a,b) if vp[a]<vp[b] else (b,a)
   edges.setdefault((int(vp[a]),int(vp[b])),[]).append((a,b,c))
 image=rgb(base);finish=rgb(mr);flat=image.reshape(-1,3);summ=np.zeros_like(flat);mass=np.zeros(len(flat),'f');records=[]
 def interp(im,xy):return np.stack([nd.map_coordinates(ch,[xy[:,1],xy[:,0]],order=1,mode='nearest') for ch in im.transpose(2,0,1)],-1)
 for edge in edges.values():
  if len(edge)!=2:continue
  (a,b,c),(e,f,g)=edge
  if np.max(abs(uv[[a,b]]-uv[[e,f]]))<2:continue
  length=max(np.linalg.norm(uv[b]-uv[a]),np.linalg.norm(uv[f]-uv[e]));t=np.linspace(0,1,max(4,int(length)+1))
  pts=p[a]+t[:,None]*(p[b]-p[a]);ds=tree.query(pts)[0];keep=ds<R
  if not keep.any():continue
  dot=((n[a]+t[:,None]*(n[b]-n[a]))*(n[e]+t[:,None]*(n[f]-n[e]))).sum(1)
  weight=np.clip(1-ds/R,0,1);weight=weight**2*(3-2*weight)*np.clip((dot-.5)/.35,0,1)
  def side(a,b,c):
   q=uv[a]+t[:,None]*(uv[b]-uv[a]);line=uv[b]-uv[a];per=np.array([-line[1],line[0]])/max(np.linalg.norm(line),1e-8)
   per*=np.sign(per@(uv[c]-uv[a]));return q,per
  q,per=side(a,b,c);r,per2=side(e,f,g)
  fa,fb=interp(finish,q+per),interp(finish,r+per2);weight*=np.clip((38-abs(fa-fb)[:,1:].max(1))/22,0,1)
  # Common limit estimated symmetrically one texel into both islands, not from stale margins.
  ca,cb=interp(image,q+per),interp(image,r+per2);mid=(ca+cb)/2
  if not (weight>.05).any():continue
  records.append(int((weight>.05).sum()))
  for centers,perp in [(q,per),(r,per2)]:
   for off in np.arange(-2,7,.5):
    u=centers+perp*off;target=mid-interp(image,u);z=np.ones(len(u)) if off<=.5 else np.full(len(u),np.exp(-((off-.5)/2.5)**2));alpha=weight*z
    for iy in [0,1]:
     for ix in [0,1]:
      uv0=np.floor(u).astype(int);x=(uv0[:,0]+ix).clip(0,2047);y=(uv0[:,1]+iy).clip(0,2047);v=(1-abs(u[:,0]-x))*(1-abs(u[:,1]-y));v=np.maximum(0,v);rr=y*2048+x
      # Don't paint into a foreign packed island: reconstructed world position must match THIS edge.
      row=ids[rr];ok=(row<0)|(np.linalg.norm(pos[row]-pts,axis=1)<.017*L);v*=ok
      np.add.at(summ,rr,v[:,None]*alpha[:,None]*target);np.add.at(mass,rr,v*(weight>0))
 rr=np.flatnonzero(mass>0);allowed=~np.asarray(Image.open(lock).convert('L')).ravel().astype(bool);rr=rr[allowed[rr]];flat[rr]=np.clip(flat[rr]+summ[rr]/mass[rr,None].clip(1),0,255)
 Image.fromarray(image.round().astype('B')).save(out/'albedo.png');(out/'costuras.json').write_text(json.dumps(dict(aristas=len(records),muestras=sum(records)),indent=2))
