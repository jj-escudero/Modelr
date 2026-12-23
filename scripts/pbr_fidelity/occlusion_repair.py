"""Offline conservative chroma fill and grazing-view seam trial for archived six-view jobs."""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

def propose(job, base):
 rgb=base.copy(); flat=rgb.reshape(-1,3)
 idx=np.fromfile(job/'index.bin','i');known=np.fromfile(job/'coverage.bin','B')[idx]>0
 pos=np.fromfile(job/'pos.bin','f').reshape(-1,3);nrm=np.fromfile(job/'nrm.bin','f').reshape(-1,3)
 support=np.zeros(len(idx),'f')
 for i,w in enumerate(WEIGHTS):
  obs=np.memmap(job/f'obs{i}.bin',dtype='f',mode='r').reshape(-1,3)
  support=np.maximum(support,obs[:,2]/w)
 anchors=np.flatnonzero(known&(support>.01))[::4];target=np.flatnonzero(~known)
 def features(ids):return np.column_stack((pos[ids],nrm[ids]*.045))
 old_all=flat[idx].astype('f');lum=np.array([.299,.587,.114]);changed=0
 if len(anchors)>=31:
  tree=cKDTree(features(anchors))
  for sub in np.array_split(target,max(1,len(target)//5000)):
   if not len(sub):continue
   ds,nb=tree.query(features(sub),k=31,workers=3);nb=anchors[nb]
   v=old_all[nb];m=np.median(v,axis=1);mad=np.median(abs(v-m[:,None]),axis=1).max(1)
   old=old_all[sub];dl=old@lum;ml=m@lum;pred=(m*(dl/np.maximum(ml,1))[:,None]).clip(0,255)
   use=(ds[:,-1]<.085)&(mad<9)&(ml>18)&(dl>12)&(abs(pred-old).max(1)>14)&(((nrm[sub,None]*nrm[nb]).sum(2)>.35).mean(1)>.75)
   flat[idx[sub[use]]]=pred[use].round().astype('B');changed+=int(use.sum())
 return rgb, dict(changed=changed,eligible=len(target),anchors=len(anchors))
def charts(path,H,W):
 words=np.fromfile(path,'<u4');nv,nf=map(int,words[:2]);f=words[2+8*nv:].reshape(-1,3)
 uv=words[2+6*nv:2+8*nv].view('f').reshape(-1,2).astype(float)
 # Weld equal geometry+UV (normal splits need not make disconnected charts).
 pos=words[2:2+3*nv].view('f').reshape(-1,3)
 _,vid=np.unique(np.round(np.column_stack((pos,uv)),6),axis=0,return_inverse=True)
 f2=vid[f];n=vid.max()+1
 mat=coo_matrix((np.ones(nf*3,'B'),(f2.ravel(),np.roll(f2,-1,axis=1).ravel())),shape=(n,n))
 _,comp=connected_components(mat,directed=False);cid=comp[f2[:,0]]
 coords=uv*np.array([W-1,H-1]);out=np.full((H,W),-1,'i')
 for face,c in zip(f,cid):
  p=coords[face];l=np.maximum(np.ceil(p.min(0)).astype(int),0);h=np.minimum(np.floor(p.max(0)).astype(int),[W-1,H-1])
  if (l>h).any():continue
  t=p[1:]-p[0];det=t[0,0]*t[1,1]-t[1,0]*t[0,1]
  if abs(det)<1e-8:continue
  x=np.arange(l[0],h[0]+1)[None,:]-p[0,0];y=np.arange(l[1],h[1]+1)[:,None]-p[0,1]
  q=(x*t[1,1]-y*t[1,0])/det;r=(y*t[0,0]-x*t[0,1])/det
  out[l[1]:h[1]+1,l[0]:h[0]+1][(q>=0)&(r>=0)&(q+r<=1)]=c
 return out

def filter_proposal(job,cameras,old,new):
 h,w=old.shape[:2]
 idx=np.fromfile(job/'index.bin','i');ids=np.full(h*w,-1,'i');ids[idx]=np.arange(len(idx))
 mask=np.fromfile(job/'coverage.bin','B').reshape(h,w)!=0
 near=nd.distance_transform_edt(~mask,return_distances=False,return_indices=True)
 src=near[0].ravel()*w+near[1].ravel()
 dest=np.flatnonzero(np.any(old!=new,axis=2).ravel());rows=ids[dest];sr=ids[src[dest]]
 require((sr>=0).all() and (rows>=0).all(), 'Inpaint candidate or its seed is outside geometry')
 if mask.ravel()[dest].any():raise ValueError('Proposal changes directly covered texels')
 pos=np.memmap(job/'pos.bin',dtype='f',mode='r').reshape(-1,3)
 world=np.linalg.norm(pos[rows]-pos[sr],axis=1)
 source=old.reshape(-1,3)[src[dest]].astype(float);curr=old.reshape(-1,3)[dest].astype(float);nextcol=new.reshape(-1,3)[dest].astype(float)
 def chrom(x):return x/(x@np.array([.299,.587,.114])).clip(12)[:,None]
 e0=np.linalg.norm(chrom(source)-chrom(curr),axis=1);e1=np.linalg.norm(chrom(source)-chrom(nextcol),axis=1)
 cams=[]
 for f in sorted(cameras.glob('*.f32')):
  c=np.fromfile(f,'f').reshape(512,512,4);ok=c[:,:,3]>0;uv=c[ok,:2];cams.append((f.stem,uv))
 if len(cams)!=6:raise ValueError('Six camera visibility buffers required')
 protected=np.zeros((h,w),bool)
 for _,uv in cams:
  x,y=(uv*np.array([w-1,h-1])).T
  for xx in [np.floor(x),np.ceil(x)]:
   for yy in [np.floor(y),np.ceil(y)]:protected[yy.astype(int).clip(0,h-1),xx.astype(int).clip(0,w-1)]=True
 # Guard a one-texel margin around the original sample footprint.
 protected=nd.binary_dilation(protected,iterations=1)
 foreign_seed=(world>.075)&(e0<.45)&(e0+.14<e1)
 chart=charts(job/'mesh.tmesh',h,w).ravel()
 topo=(chart[dest]>=0)&(chart[src[dest]]>=0)&(chart[dest]!=chart[src[dest]])
 # Independently recover the alternative colour from *covered, same-chart*
 # neighbours of the target: reject if donors come only from other charts,
 # have incompatible normals or disagree with the proposed chroma.
 gate=foreign_seed & topo & ~protected.ravel()[dest]
 backup=np.zeros(len(dest),bool);ids2=np.flatnonzero(gate)
 for cid in np.unique(chart[dest[ids2]]):
  q=ids2[chart[dest[ids2]]==cid]; anchors=np.flatnonzero(mask.ravel()[idx]&(chart[idx]==cid))[::5]
  if len(anchors)<32:continue
  dist,nb=cKDTree(pos[anchors]).query(pos[rows[q]],k=32);nb=anchors[nb]
  normal=np.memmap(job/'nrm.bin',dtype='f',mode='r').reshape(-1,3)
  normdot=(normal[rows[q],None]*normal[nb]).sum(2)
  c=old.reshape(-1,3)[idx[nb]].astype(float);cl=c/(c@np.array([.299,.587,.114])).clip(12)[:,:,None]
  agreement=(np.linalg.norm(cl-chrom(nextcol[q])[:,None,:],axis=2)<.35)&(normdot>.30)&(dist<.095)
  backup[q]=agreement.sum(1)>=23
 # Abstain if preserving apparent luma still requires a large RGB transfer.
 use=gate&backup&(abs(curr-nextcol).max(1)<=48)
 sel=dest[use];result=old.copy();result.reshape(-1,3)[sel]=new.reshape(-1,3)[sel]
 return result, len(sel)

def soften_visibility(job,base):
 a=base.copy();flat=a.reshape(-1,3)
 idx=np.fromfile(job/'index.bin','i');pos=np.fromfile(job/'pos.bin','f').reshape(-1,3);nrm=np.fromfile(job/'nrm.bin','f').reshape(-1,3)
 cols=flat[idx].astype('f'); orig=np.array(Image.open(job/'bake0.png').convert('RGB')).reshape(-1,3)[idx].astype('f')
 obs=[np.memmap(job/f'obs{i}.bin',dtype='f',mode='r').reshape(-1,3) for i in range(6)]
 W=np.stack([o[:,2] for o in obs],axis=1);vw=np.array(WEIGHTS)
 sheet=np.array(Image.open(job/'decoder-color.png').convert('RGB'),dtype='f')
 def sample(i,rows):
  y,x=obs[i][rows,:2].T;t=sheet[:,i*512:(i+1)*512,:]
  return np.stack([nd.map_coordinates(ch,[y,x],order=1,mode='nearest') for ch in t.transpose(2,0,1)],axis=1)
 def feat(rows):return np.column_stack((pos[rows],.012*nrm[rows]))
 def locally_smooth(i,rs):
  y,x=obs[i][rs,:2].round().astype(int).T
  return smooth[i][y.clip(0,511),x.clip(0,511)]
 smooth=[]
 for i in range(6):
  t=sheet[:,i*512:(i+1)*512].mean(2);smooth.append(nd.maximum_filter(t,3)-nd.minimum_filter(t,3)<24)
 count=0;active=(W>0).sum(1)
 for i in range(6):
  for j in range(6):
   if i==j:continue
   # Witness j continues through the visibility drop of i. Select exclusively one/two-view regions.
   anchors=np.flatnonzero((W[:,i]==0)&(W[:,j]/vw[j]>.03)&(active==1))[::3]
   rs=np.flatnonzero((W[:,i]>W[:,j])&(W[:,i]/vw[i]<.18)&(W[:,j]/vw[j]>.014)&(active==2)&(abs(cols-orig).max(1)<4))
   if not len(anchors) or not len(rs):continue
   d,ix=cKDTree(feat(anchors)).query(feat(rs),workers=2);near=anchors[ix]
   keep=(d<.014)&((nrm[rs]*nrm[near]).sum(1)>.72)&locally_smooth(i,rs)&locally_smooth(j,rs)
   rs,near,d=rs[keep],near[keep],d[keep]
   v=sample(j,rs);w=sample(i,rs);v2=sample(j,near)
   # Respect genuine boundaries in continuing camera and reject unrelated nearby material.
   use=(abs(v-v2).max(1)<18)&(abs(w-v).max(1)>28)&(abs(cols[near]-v2).max(1)<8)
   rs,d,v=rs[use],d[use],v[use]
   alpha=(1-np.minimum(d/.014,1))**1.3
   flat[idx[rs]]=(cols[rs]+alpha[:,None]*(v-cols[rs])).clip(0,255).round().astype('B')
   count+=len(rs)
 return a, count

ATLAS = 2048
VIEW = 512
WEIGHTS = (1, .1, .5, .1, .05, .05)

def require(condition, message):
    if not condition:
        raise ValueError(message)

def image_format(path, size):
    with Image.open(path) as im:
        require(im.format == "PNG" and im.size == size and im.mode in ("RGB", "RGBA"),
                f"{path}: expected RGB PNG {size}")
        if im.mode == "RGBA":
            require(im.getchannel("A").getextrema()==(255,255), f"{path}: non-opaque alpha")
        im.load()

def validate(job, cameras, albedo):
    require(np.little_endian, "Only little-endian hosts are supported for this archive")
    image_format(albedo, (ATLAS, ATLAS))
    idx = np.fromfile(job / "index.bin", "<i4")
    require((job/"index.bin").stat().st_size == 4*len(idx) and 0 < len(idx) <= ATLAS**2 and
            idx[0] >= 0 and idx[-1] < ATLAS**2 and np.all(idx[1:] > idx[:-1]),
            "Invalid sparse texel index or non-row-major ordering")
    def triple(name):
        p = job / name
        require(p.stat().st_size == len(idx)*12, f"{p}: invalid sparse buffer length")
        arr = np.memmap(p, dtype="<f4", mode="r").reshape(-1,3)
        require(np.isfinite(arr).all(), f"{p}: non-finite sample")
        return arr
    pos = triple("pos.bin")
    extent = np.ptp(pos, axis=0).max()
    require(.8 <= extent <= 1.25 and abs(pos).max() < .7,
            f"Unsupported world-space normalization: maximum axis extent {extent:g}")
    normal = np.linalg.norm(triple("nrm.bin"), axis=1)
    require(normal.min() > .1 and normal.max() < 1.01, "Invalid normals")
    cov = np.fromfile(job/"coverage.bin","B")
    require(len(cov)==ATLAS**2 and np.isin(cov,[0,1,255]).all(), "Invalid coverage mask")
    surface=np.zeros(ATLAS**2,bool);surface[idx]=True
    require(not (cov[~surface]!=0).any() and (cov[idx]!=0).any(), "Invalid coverage domain")
    for i, weight in enumerate(WEIGHTS):
        obs=triple(f"obs{i}.bin")
        require(obs[:,2].min()>=0 and obs[:,2].max()<=weight*1.001,
                f"obs{i}: unsupported camera order or weight")
        seen=obs[:,2]>0
        if seen.any():
            coords=obs[seen,:2]
            require(coords.min()>=-.501 and coords.max()<=511.501, f"obs{i}: invalid image coordinates")
    mesh=job/"mesh.tmesh";words=np.fromfile(mesh,"<u4")
    require(len(words)>=2 and mesh.stat().st_size==4*len(words), "Malformed mesh")
    nv,nf=map(int,words[:2])
    require(nv>0 and nf>0 and len(words)==2+8*nv+3*nf and
            words[2+8*nv:].max()<nv and np.isfinite(words[2:2+8*nv].view("<f4")).all(),
            "Invalid mesh counts, face indices or non-finite vertex data")
    uv=words[2+6*nv:2+8*nv].view("<f4")
    require(uv.min()>=-.001 and uv.max()<=1.001,"Unsupported UV layout")
    maps=sorted(cameras.glob("*.f32")); require(len(maps)==6,"Expected six camera UV/depth/mask buffers")
    for f in maps:
        require(f.stat().st_size==VIEW*VIEW*16, f"{f}: invalid camera buffer length")
        c=np.memmap(f,dtype="<f4",mode="r").reshape(-1,4);ok=c[:,3]>0
        require(np.isfinite(c[:,3]).all() and ok.any() and np.isfinite(c[ok]).all()
                and c[ok,:2].min()>=-.001 and c[ok,:2].max()<=1.001, f"{f}: invalid visible samples")
    needed=[(job/"decoder-color.png",(3072,512)),(job/"bake0.png",(2048,2048))]
    missing=[p.name for p,_ in needed if not p.exists()]
    for p,size in needed:
        if p.exists(): image_format(p,size)
    return missing

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("job","cameras","albedo"):parser.add_argument(name,type=Path)
    parser.add_argument("--out",type=Path,help="New RGB PNG; never overwrites")
    parser.add_argument("--dry-run",action="store_true",help="Run both passes and report; write no texture")
    args=parser.parse_args()
    require(bool(args.out) != args.dry_run,"Choose either --out NEW.png or --dry-run")
    if args.out:
        require(args.out.suffix.lower()==".png" and not args.out.exists(),"Output must be a new .png")
    missing=validate(args.job,args.cameras,args.albedo)
    base=np.array(Image.open(args.albedo).convert("RGB"))
    proposed,info=propose(args.job,base)
    accepted,n=filter_proposal(args.job,args.cameras,base,proposed)
    if missing:
        result=accepted
        seam={"status":"abstained","missing":missing}
    else:
        result,eligible=soften_visibility(args.job,accepted)
        seam={"status":"evaluated","eligible":eligible,"changed":int(np.any(result!=accepted,axis=2).sum())}
    report={"inputRGB_SHA256":hashlib.sha256(base.tobytes()).hexdigest(),"proposal":info,
            "acceptedHoleTexels":n,"visibility":seam,"totalChanged":int(np.any(result!=base,axis=2).sum()),
            "outputRGB_SHA256":hashlib.sha256(result.tobytes()).hexdigest(),"dryRun":args.dry_run}
    if args.out:
        with args.out.open("xb") as file:Image.fromarray(result).save(file,format="PNG")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    try:main()
    except (ValueError,OSError) as exc:raise SystemExit(str(exc))
