"""Sparse guide-token correspondence from the CURRENT visible 3D surface.
No guide RGB, error map, material class, or validation image chooses a token;
RGBA copies are verified for provenance only. Holes without a view fall back
to the existing learned global prior. Storage O(queries*k), not prompts*queries.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from PIL import Image
from scipy import ndimage as nd
VIEWS=('front','left','back','right','top','bottom')
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def unit(n):return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-8)
def native_matrix(key,n):
 # Rows map renderer world xyz to image (y,x) and camera depth. These are
 # PaintPipeline's four cardinal poses and two pole poses, not guessed axes.
 axes={'front':((0,0,1),(-1,0,0),(0,1,0)),'left':((0,0,1),(0,-1,0),(-1,0,0)),
       'back':((0,0,1),(1,0,0),(0,-1,0)),'right':((0,0,1),(0,1,0),(1,0,0)),
       'top':((0,1,0),(-1,0,0),(0,0,-1)),'bottom':((0,1,0),(1,0,0),(0,0,1))}
 basis=np.asarray(axes[key],float).T;scale=(n-1)/1.2
 return np.vstack([basis*[scale,scale,1],[(n-1)/2,(n-1)/2,-1.45]])
def camera(v,mask,key=None):
 n=v.shape[0];hit=v[...,7]>0;Y,X=np.where(nd.binary_erosion(hit,iterations=2))
 stride=max(1,len(X)//8192);y,x=Y[::stride],X[::stride];P=np.c_[v[y,x,:3],np.ones(len(y))]
 dest=np.c_[y,x,v[y,x,6]]
 if len(P)>=16:M,_,rank,_=np.linalg.lstsq(P,dest,rcond=None)
 else:rank=0
 if rank<4:
  if key is None:raise ValueError('rank-deficient camera needs native pose')
  M=native_matrix(key,n)
  if len(P):
   # Recover the capture's pixel scale/offset using only identifiable in-plane
   # axes. A plane does not identify its depth slope, so retain the known eye.
   for i in [0,1]:
    axis=unit(M[:3,i]);x1=P[:,:3]@axis
    if np.ptp(x1)>.01:
     slope,off=np.linalg.lstsq(np.c_[x1,np.ones(len(x1))],dest[:,i],rcond=None)[0]
     M[:3,i]=slope*axis;M[3,i]=off
   M[3,2]=np.median(dest[:,2]-P[:,:3]@M[:3,2])
 if len(P):
  err=np.abs(P@M-dest)
  if np.max(err[:,:2])>.25 or np.max(err[:,2])>.001:raise ValueError('camera cannot be reconstructed')
 z=v[...,6];inside=nd.binary_erosion(hit&(mask>.92),iterations=2)&((nd.maximum_filter(z,3)-nd.minimum_filter(z,3))<.035)
 return dict(position=v[...,:3],normal=unit(v[...,3:6]),inside=inside,matrix=M,eye=unit(M[:3,2]))
def grid_scores(geom,sources,order,g):
 n=geom[0].shape[0];s=n//g;assert s*g==n and len(sources)==len(order)
 # Sample the spatial extent of the query cell, not a single texel or a nearest 3D point.
 offsets=np.minimum(s-1,((np.arange(4)+.5)*s/4).astype(int))
 yy,xx=np.meshgrid(np.arange(g),np.arange(g),indexing='ij')
 dy,dx=np.meshgrid(offsets,offsets,indexing='ij');sy=yy.reshape(-1,1)*s+dy.ravel();sx=xx.reshape(-1,1)*s+dx.ravel()
 pos,nor,hit=geom;P=pos[sy,sx];N=unit(nor[sy,sx]);valid=hit[sy,sx];nq=g*g
 # A token straddling a silhouette or a hard crease cannot vote on the correspondence.
 mu=unit((N*valid[...,None]).sum(1));coherent=(valid.sum(1)>=12)&(((N*mu[:,None]).sum(2)*valid).sum(1)/valid.sum(1).clip(1)>.8)
 codes=[];weights=[];offset=0
 for i,key in enumerate(order):
  src=sources[key];side=g//2 if i and g>=16 else g;h,w=src['inside'].shape;assert h==w==n
  proj=P@src['matrix'][:3]+src['matrix'][3];y,x=proj[...,0],proj[...,1];iy=np.rint(y).astype(int).clip(0,h-1);ix=np.rint(x).astype(int).clip(0,w-1)
  dp=np.linalg.norm(P-src['position'][iy,ix],axis=2);dn=(N*src['normal'][iy,ix]).sum(2);angle=np.abs(N@src['eye'])
  v=valid&coherent[:,None]&(y>=0)&(x>=0)&(y<=n-1)&(x<=n-1)&src['inside'][iy,ix]&(dp<.012)&(dn>.8)&(angle>.35)
  ty=np.floor((y+.5)*side/n).astype(int).clip(0,side-1);tx=np.floor((x+.5)*side/n).astype(int).clip(0,side-1)
  # Tokens dominated by the image background are not a local appearance anchor.
  fg=src['inside'].reshape(side,n//side,side,n//side).mean((1,3))
  v&=fg[ty,tx]>.68
  codes.append(offset+ty*side+tx);weights.append(np.where(v,angle**2*dn.clip(0,1)/16,0));offset+=side*side
 codes=np.concatenate(codes,axis=1);weights=np.concatenate(weights,axis=1)
 ix=np.zeros((nq,4),'<i4');wt=np.zeros((nq,4),'<f4');c=np.zeros(nq,'<f4')
 for row in np.flatnonzero(coherent):
  take=weights[row]>0
  if not take.any():continue
  k,inv=np.unique(codes[row,take],return_inverse=True);w=np.bincount(inv,weights=weights[row,take]);best=np.argsort(-w,kind='stable')[:4];best=best[w[best]>=.10]
  if not len(best):continue
  local=w[best];ix[row,:len(best)]=k[best];wt[row,:len(best)]=local/local.sum();c[row]=.5*min(1,local.sum())
 return ix,wt,c
def run(parent,cap,cams,out,anchor):
 job=parent.parent;req=json.loads((job/'request.json').read_text());reg=json.loads((cams/'registration.json').read_text());keys=[k for k in VIEWS if k in req['references']]
 if (set(keys)!=set(req['references']) or not set(VIEWS[:4])<=set(keys) or anchor not in keys or reg['size']!=512 or
     reg['meshSHA256']!=digest(parent/'mesh.tmesh') or reg['requestSHA256']!=digest(job/'request.json') or set(reg['guideSHA256'])!=set(keys)):
  raise ValueError('native registration does not describe this job')
 order=[anchor]+[k for k in keys if k!=anchor];sources={};control_sha={};geoms=[]
 for i,k in enumerate(VIEWS):
  path=cap/(k+'.png')
  if (k in keys)!=path.exists():raise ValueError('missing or spurious photograph: '+k)
  if k in keys:
   ref=np.asarray(Image.open(cams/(k+'-ref.png')).convert('RGB'));mask=np.asarray(Image.open(cams/(k+'-mask.png')).convert('L'))
   with Image.open(path) as im:rgba=np.asarray(im.convert('RGBA'))
   if digest(Path(req['references'][k]))!=reg['guideSHA256'][k] or not np.array_equal(ref,rgba[...,:3]) or not np.array_equal(mask,rgba[...,3]):raise ValueError('guide pixels do not match registered photograph: '+k)
   v=np.memmap(job/f'view{i}.bin','<f4','r',shape=(512,512,8));ray=np.memmap(cams/(k+'.f32'),'<f4','r',shape=(512,512,4))
   if not np.array_equal(ray[...,3]>0,v[...,7]>0) or not np.allclose(v[...,6],ray[...,2],atol=2e-5,rtol=0):raise ValueError('stale geometry '+k)
   sources[k]=camera(v,mask/255.,k)
  ps=cap/(k+'-p.f32');ns=cap/(k+'-n.f32');p=np.memmap(ps,'<f4','r',shape=(512,512,3));normal=np.memmap(ns,'<f4','r',shape=p.shape)
  control_sha[k]=[digest(ps),digest(ns)];geoms.append(((.5-p)*1.15,normal*2-1,np.any(p<.99999,axis=2)))
 from side_guide_geometry import compare_side_views
 raw_alpha={};render_hit={}
 for k in ('left','right'):
  with Image.open(req['references'][k]) as im:
   raw_alpha[k]=np.asarray(im.convert('RGBA'))[...,3]>127
  render_hit[k]=np.memmap(cams/(k+'.f32'),'<f4','r',shape=(512,512,4))[...,3]>0
 side=compare_side_views(raw_alpha,render_hit)
 from observed_photos import unique_sources
 unique=set(unique_sources(req['references'],keys))
 for k in set(keys)-unique:sources[k]['inside'][:]=False
 if side['status']=='contradicted':
  # Both photos still feed global conditioning; neither may act as a geometrically
  # registered witness. Never reorder or silently mirror a user's photographs.
  for k in ('left','right'):sources[k]['inside'][:]=False
 out.mkdir();info={}
 for g in (8,16,32,64):
  r=[grid_scores(geom,sources,order,g) for geom in geoms];idx,wt,conf=[np.concatenate(v) for v in zip(*r)]
  for name,z in [('indices.i32',idx),('weights.f32',wt),('confidence.f32',conf)]:z.tofile(out/(str(g)+'-'+name))
  info[g]=dict(active=int((conf>0).sum()),total=len(conf),coverage_by_control={k:int((v[2]>0).sum()) for k,v in zip(VIEWS,r)})
 meta=dict(schema=1,controls=list(VIEWS),conditioningOrder=order,grids=[8,16,32,64],k=4,guideSHA256=reg['guideSHA256'],controlSHA256=control_sha,sideOrientation=side,ambiguousPhotos=[k for k in keys if k not in unique],meshSHA256=reg['meshSHA256'],stats=info)
 (out/'plan.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('parent',type=Path);p.add_argument('capsule',type=Path);p.add_argument('registered',type=Path);p.add_argument('output',type=Path);p.add_argument('--anchor',default='front');a=p.parse_args();run(a.parent.resolve(),a.capsule.resolve(),a.registered.resolve(),a.output.resolve(),a.anchor)
