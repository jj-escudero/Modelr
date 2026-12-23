"""Optional PBR postprocess (D). Requires numpy, scipy, Pillow and scikit-learn.
Use --help for inputs. The sparse solve scales with subdivided triangle count.
"""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from scipy.sparse.linalg import factorized
import argparse, hashlib

parser=argparse.ArgumentParser(description="Extend reference materials over uncovered Modelr PBR surface texels; never edit covered texels.")
for arg in ("mesh","albedo","covered","holes","output"):
 parser.add_argument("--"+arg, required=True,type=Path)
parser.add_argument("--references",nargs="+",required=True,type=Path,help="Transparent reference PNGs")
args=parser.parse_args()
if args.output.exists(): parser.error("Choose a new output directory; existing files are never replaced.")
B=np.array(Image.open(args.albedo).convert("RGB"));n=len(B)
known=np.asarray(Image.open(args.covered).convert("L"))>128
holes=np.asarray(Image.open(args.holes).convert("L"))>128
if known.shape!=(n,n) or holes.shape!=known.shape or B.shape!=(n,n,3) or np.any(holes&known):
 parser.error("Expected square matching maps and disjoint coverage / holes.")
def material_reference_samples(paths):
 """One independent vote per distinct observation used by this palette."""
 rng=np.random.default_rng(42);samples=[];seen=set()
 for path in paths:
  with Image.open(path) as source:
   im=np.asarray(source.convert("RGBA"))
  mask=im[:,:,3]>250;fg=im[:,:,:3][mask]
  if not len(fg):raise ValueError(f"No opaque foreground in {path}")
  # The palette never observes RGB outside this mask. Ignore it also when
  # identifying re-encodings. Keep draw order untouched for distinct guides.
  signature=hashlib.sha256(np.asarray(im.shape[:2],'<u8').tobytes())
  signature.update(np.packbits(mask).tobytes());signature.update(fg)
  key=signature.digest()
  if key in seen:continue
  seen.add(key);samples.append(fg[rng.choice(len(fg),20000)])
 return samples

try:samples=material_reference_samples(args.references)
except ValueError as exc:parser.error(str(exc))
# Perceptual coordinates: use only the references to learn appearance clusters.
def feature(rgb):
 x=rgb.astype(float)/255; x=np.where(x<.04045,x/12.92,((x+.055)/1.055)**2.4)
 xyz=x@np.array([[.41246,.21267,.01933],[.35758,.71515,.11919],[.18044,.07218,.95030]])/np.array([.95047,1,1.08883]);f=np.where(xyz>.008856,np.cbrt(xyz),7.787*xyz+16/116)
 return np.stack([116*f[:,1]-16,500*(f[:,0]-f[:,1]),200*(f[:,1]-f[:,2])],axis=1)
cl=MiniBatchKMeans(n_clusters=8,random_state=42,n_init=3).fit(feature(np.vstack(samples)))
d=args.mesh.read_bytes();nv,nf=map(int,np.frombuffer(d,'<i4',2))
if min(nv,nf)<=0 or len(d)!=8+32*nv+12*nf: parser.error('Invalid Modelr .tmesh')
V=np.frombuffer(d,'<f4',nv*3,8).reshape(-1,3);uv=np.frombuffer(d,'<f4',nv*2,8+nv*24).reshape(-1,2);F=np.frombuffer(d,'<u4',nf*3,8+nv*32).reshape(-1,3)
if F.max()>=nv or not np.isfinite(V).all() or not np.isfinite(uv).all() or uv.min()<0 or uv.max()>1: parser.error("Invalid indices, vertices or UVs")
# Uniform triangle subdivision with welded edge nodes: propagation follows topology, not ambient distance.
s=max(1,min(9,int(np.sqrt(320000/max(nf,1)))));ij=[(i,j) for i in range(s+1) for j in range(s+1-i)];idx={k:t for t,k in enumerate(ij)};w=np.array([(1-(i+j)/s,i/s,j/s) for i,j in ij]);local=cKDTree(w)
# Construct subdivision node identities from triangle incidence, never from
# the sampled position. Equal interior positions are not proof of adjacency.
def subdivision_nodes(V,F,s,ij):
 nf=len(F)
 _,vertex_id=np.unique(V,axis=0,return_inverse=True)
 corners=vertex_id.reshape(-1)[F]
 nxt=np.roll(corners,-1,axis=1)
 pairs=np.stack((np.minimum(corners,nxt),np.maximum(corners,nxt)),axis=-1)
 unique_edges,edge_id=np.unique(pairs.reshape(-1,2),axis=0,return_inverse=True)
 edge_id=edge_id.reshape(nf,3)
 # Exact position adjacency is ambiguous at non-manifold contacts. Preserve
 # only pairs established by the actual indexed mesh there. Isolated split
 # seam incidences and explicitly non-manifold edges must not share donors.
 edge_count=np.bincount(edge_id.ravel(),minlength=len(unique_edges))
 ambiguous=edge_count[edge_id]>2
 if ambiguous.any():
  raw_next=np.roll(F,-1,axis=1)
  raw_pairs=np.stack((np.minimum(F,raw_next),np.maximum(F,raw_next)),axis=-1)
  _,raw_group,raw_count=np.unique(raw_pairs[ambiguous],axis=0,return_inverse=True,return_counts=True)
  raw_group=raw_group.ravel()
  explicit_pair=raw_count[raw_group]==2
  isolated=len(unique_edges)+len(raw_count)+np.arange(len(raw_group))
  edge_id[ambiguous]=np.where(explicit_pair,len(unique_edges)+raw_group,isolated)
 nedge=int(edge_id.max())+1
 # At a vertex, weld only along an incident, shared, nondegenerate edge.
 # Separate fans can touch at the same vertex even on one connected mesh.
 corner_ids=np.arange(nf*3).reshape(nf,3)
 start=corners<nxt
 valid=corners!=nxt
 side=3*nf+2*edge_id
 row=np.concatenate((corner_ids[valid],np.roll(corner_ids,-1,axis=1)[valid]))
 col=np.concatenate(((side+~start)[valid],(side+start)[valid]))
 total=3*nf+2*nedge
 graph=sparse.coo_matrix((np.ones(len(row),dtype=bool),(row,col)),shape=(total,total))
 nfan,fan=connected_components(graph,directed=False)
 fan=fan[:nf*3].reshape(nf,3)
 edge_end=nfan+nedge*(s-1)
 ids=np.empty((nf,len(ij)),dtype=np.int64)
 for t,(i,j) in enumerate(ij):
  bary=(s-i-j,i,j)
  if s in bary: ids[:,t]=fan[:,bary.index(s)]
  elif 0 in bary:
   e=(bary.index(0)+1)%3
   step=bary[(e+1)%3]
   pos=np.where(start[:,e],step,s-step)
   ids[:,t]=nfan+edge_id[:,e]*(s-1)+pos-1
   # A collapsed edge has no two distinct endpoints; don't join other faces.
   bad=~valid[:,e]
   ids[bad,t]=edge_end+np.flatnonzero(bad)*len(ij)+t
  else: ids[:,t]=edge_end+np.arange(nf)*len(ij)+t
 return np.unique(ids,return_inverse=True)[1].reshape(ids.shape)

world=np.einsum('lc,fcd->fld',w,V[F])
ids=subdivision_nodes(V,F,s,ij);invid=ids.ravel();N=invid.max()+1
edges=np.array([(t,idx[(i+di,j+dj)]) for t,(i,j) in enumerate(ij) for di,dj in [(1,0),(0,1),(1,-1)] if (i+di,j+dj) in idx])
a=ids[:,edges[:,0]].ravel();b=ids[:,edges[:,1]].ravel()
length=np.linalg.norm(world[:,edges[:,0]]-world[:,edges[:,1]],axis=2).ravel()
G=sparse.coo_matrix((1/np.maximum(length,0.0005),(a,b)),shape=(N,N)).tocsr();G=G+G.T
degree=np.asarray(G.sum(axis=1)).ravel()
# Use supported donors away from coverage boundaries; never train on already filled color.
xy=np.rint(np.einsum('lc,fcd->fld',w,uv[F])*(n-1)).astype(int).reshape(-1,2);x,y=xy.T
valid=distance_transform_edt(known)[y,x]>=4
station=invid[valid];rgb=B[y[valid],x[valid]];lab=cl.predict(feature(rgb)) if len(rgb) else np.empty(0,dtype=int)
K=cl.n_clusters;P=np.zeros((N,K));np.add.at(P,(station,lab),1)
colors=np.zeros((N,K,3));np.add.at(colors,(station,lab),rgb/255)
cnt=P.sum(1);P/=np.maximum(cnt[:,None],1);colors/=np.maximum(cnt[:,None,None],1)
cc,labels=connected_components(G,directed=False)
def solve(anchor,P,colors):
 ok=np.bincount(labels,weights=anchor,minlength=cc)[labels]>0
 unknown=~anchor & ok; ix=np.flatnonzero(unknown);bd=np.flatnonzero(anchor)
 out=P.copy();clr=colors.copy()
 if len(ix):
  L=(sparse.diags(degree)-G).tocsr();lu=factorized(L[ix,:][:,ix].tocsc())
  A=G[ix,:][:,bd];out[ix]=lu(A@P[bd]);clr[ix]=lu(A@colors[bd].reshape(len(bd),-1)).reshape(-1,K,3)
 return out,clr,ok
anchor=cnt>0
probs,colors,ok=solve(anchor,P,colors)
result=B.copy();filled=np.zeros(holes.shape,bool)
for fi,tri in enumerate(uv[F]*(n-1)):
 x0,y0=np.maximum(0,np.floor(tri.min(0)).astype(int));x1,y1=np.minimum(n-1,np.ceil(tri.max(0)).astype(int))
 yy,xx=np.where(holes[y0:y1+1,x0:x1+1]&~filled[y0:y1+1,x0:x1+1]);xx+=x0;yy+=y0
 if len(xx)==0:continue
 m=(tri[1:]-tri[0]).T
 if abs(np.linalg.det(m))<1e-8:continue
 bary=(np.stack([xx,yy],1)-tri[0])@np.linalg.inv(m).T;ww=np.column_stack([1-bary.sum(1),bary]);keep=ww.min(1)>=-1e-6
 if not keep.any():continue
 xx,yy,ww=xx[keep],yy[keep],ww[keep]
 dist,verts=local.query(ww,k=3);vs=ids[fi,verts];weights=1/np.maximum(dist,1e-6)**2;weights/=weights.sum(1)[:,None]
 conf=np.einsum('ij,ijk->ik',weights,probs[vs]);cls=conf.argmax(1);peak=conf.max(1)
 # No new detail on a single weak vote: keep the original when support is ambiguous.
 use=(peak>=.60)&ok[vs].all(1)
 rgb=np.einsum('ij,ijk->ik',weights,colors[vs,cls[:,None],:])/np.maximum(peak[:,None],1e-8)
 result[yy[use],xx[use]]=np.rint(np.clip(rgb[use],0,1)*255).astype('uint8');filled[yy[use],xx[use]]=True
print('mesh nodes',N,'reference classes',K,'holes',holes.sum(),'assigned',filled.sum(),'remaining',(holes&~filled).sum(),'changed outside',np.any(result!=B,axis=2)[~holes].sum(),flush=True)
args.output.mkdir(parents=True,exist_ok=False)
Image.fromarray(result).save(args.output/'D.png');Image.fromarray(filled).save(args.output/'applied.png')
