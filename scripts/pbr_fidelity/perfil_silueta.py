"""Use independent shape contours to register the low-frequency *relative* swing
of a connected cross-section. Never paste the reference. Require repeated
agreement on neighbouring cross-sections, candidate Paint direction and
six-camera vetoes. Evaluate both axis families; no asset ROIs or labels."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from PIL import Image
from material_vote import rgb,sample,keys,weights
def chords(b,c,g,u,gm):
 m=u[...,3]>0;z=u[...,2]
 def clean(t,mask):
  w=nd.gaussian_filter(mask.astype('f'),2.3).clip(.01)
  return np.stack([nd.gaussian_filter(ch*mask,2.3)/w for ch in t.transpose(2,0,1)],-1)
 bb,cc=clean(b,m),clean(c,m);gg=clean(g,gm);scores=[]
 for transpose in [False,True]:
  conv=lambda v:v.swapaxes(0,1) if transpose else v
  U,V,B,C,G,Z=map(conv,[m,gm,bb,cc,gg,z]);pred=np.zeros(U.shape,'f');chroma=lambda a:(a+12)/(a.sum(1,keepdims=True)+36)
  def spans(row):
   d=np.diff(np.r_[False,row,False].astype('i'));return list(zip(np.where(d==1)[0],np.where(d==-1)[0]))
  for y in range(1,len(U)-1):
   src,tgt=spans(U[y]),spans(V[y])
   for l,r in src:
    w=r-l
    if not 14<=w<=220:continue
    match=[(j,k) for j,k in tgt if max(abs(j-l),abs(k-r))<min(10,.21*w) and abs((k-j)/w-1)<.25]
    if len(match)!=1:continue
    j,k=match[0];x=np.arange(l,r);t=(x-l+.5)/w;xx=j+t*(k-j)-.5
    gc=np.stack([np.interp(xx,np.arange(len(G[y])),v) for v in G[y].T],1)
    bc,cc0=B[y,x],C[y,x];inside=(t>.075)&(t<.925);dx=np.gradient(Z[y,x])
    if np.max(abs(dx[inside]))>.038:continue
    chrom1,chrom2=chroma(cc0),chroma(gc)
    if max(np.ptp(chrom1[inside],axis=0).max(),np.ptp(chrom2[inside],axis=0).max())>.065:continue
    if np.median(abs(chrom1[inside]-chrom2[inside]).max(1))>.065:continue
    a,h,q=[o.mean(1) for o in (bc,cc0,gc)];ed=h-a
    # Compare average contrast across low and high receiver ranks. A shifted
    # line can't qualify by itself; the full broad guide must support the trend.
    lo,hi=np.percentile(h[inside],[26,68]);dark=(h<=lo)&inside;bright=(h>=hi)&inside
    if min(dark.sum(),bright.sum())<4:continue
    swing=np.median(h[bright])-np.median(h[dark]);want=np.median(q[bright])-np.median(q[dark])
    old_swing=np.median(a[bright])-np.median(a[dark])
    if not (swing>8 and want>=0 and swing-want>4 and old_swing-swing>3):continue
    # Keep the actual dark anchor, not the guide's possibly different illumination.
    dh=h-np.median(h[dark]);dq=q-np.median(q[dark]);s=np.minimum(np.maximum(dh-dq,0),np.maximum(-ed,0))
    s*=np.clip((t-.05)/.11,0,1)*np.clip((.95-t)/.11,0,1)
    pred[y,x]=-s
  # Parallel nearby chords are separate contour samples; require a broad
  # neighborhood, then soft support instead of stamped line/point corrections.
  smooth=nd.median_filter(pred,size=(7,3));pred=np.minimum(abs(pred),abs(smooth))*-1
  scores.append(conv(pred))
 return np.minimum(*scores)
def proposed_step(job,cams,A,B):
 A,B=[np.asarray(im,dtype="f") for im in (A,B)]
 idx=np.fromfile(job/'index.bin','i4');aa,bb=[m.reshape(-1,3)[idx] for m in (A,B)];q=np.flatnonzero(abs((bb-aa).mean(1))>4);S=[];W=[];V=[];report={}
 if not len(q):return B.astype("B"),report
 for i,k in enumerate(keys):
  if not (cams/(k+'-ref.png')).exists():continue
  u=np.fromfile(cams/(k+'.f32'),'f').reshape(512,512,4);y,x=u[...,1]*2047,u[...,0]*2047;gm=np.asarray(Image.open(cams/(k+'-mask.png')).convert('L'))>245;v=(u[...,3]>0)&gm
  b,c=[sample(m,y,x) for m in (A,B)];g=rgb(cams/(k+'-ref.png'));s=chords(b,c,g,u,gm)
  oy,ox,wt=np.memmap(job/f'obs{i}.bin','f','r').reshape(-1,3)[q].T;Y,X=np.rint(oy).astype(int).clip(0,511),np.rint(ox).astype(int).clip(0,511)
  a=nd.map_coordinates(s,[oy,ox],order=1,mode='nearest');f=wt/weights[i];valid=(abs(c[Y,X]-bb[q]).max(1)<16)&(abs(b[Y,X]-aa[q]).max(1)<16)&(f>.025)&(nd.distance_transform_edt(v)[Y,X]>3)
  gl=nd.gaussian_filter(g.mean(2),1.5);cap=(bb[q].mean(1)-nd.maximum_filter(gl,5)[Y,X]-2).clip(0,255);V.append(np.where(valid&(f>.09),cap,255))
  S.append(np.where(valid,a,0));W.append(f);report[k]=dict(pixeles=int((s<-2).sum()),texels=int((valid&(a< -2)).sum()))
 S,W=np.array(S),np.array(W);ed=(bb[q]-aa[q]).mean(1);w=((S*ed>0)&(abs(S)>2))*W;delta=(S*w).sum(0)/w.sum(0).clip(.01)*np.clip(w.max(0)/.32,0,1);delta=np.sign(ed)*np.minimum.reduce([abs(delta),abs(ed),np.min(V,axis=0)])
 dst=B.copy();delta=delta.clip(-bb[q].min(1),255-bb[q].max(1)).round();dst.reshape(-1,3)[idx[q]]=bb[q]+delta[:,None]
 return dst.round().clip(0,255).astype("B"),report
def limit_step(job,a,b,grad=1.25):
 a,b=[np.asarray(im,dtype='f') for im in (a,b)];idx=np.fromfile(job/'index.bin','i4');v0,v1=[m.reshape(-1,3)[idx] for m in (a,b)];d=(v1-v0);
 if np.ptp(d,axis=1).max()>1 or d.max()>0:raise ValueError("Expected a bounded achromatic darkening proposal")
 if not np.isfinite(grad) or grad<1:raise ValueError("Invalid slope bound")
 s=-d.mean(1);active=np.flatnonzero(s>.5)
 if not len(active):return a.astype('B')
 p=np.fromfile(job/'pos.bin','f').reshape(-1,3)
 scale=None
 for i in range(len(keys)):
  views=np.memmap(job/f'view{i}.bin','f','r').reshape(512,512,8)
  y,x=np.where(views[...,7]>0)
  if len(x)<128 or np.ptp(x)<8:continue
  points=views[y[::31],x[::31],:3];cx=x[::31];coords=points-points.mean(0)
  axis=np.linalg.lstsq(coords,cx-cx.mean(),rcond=None)[0];v=np.linalg.norm(axis)
  if np.isfinite(v) and v>0 and np.percentile(abs(coords@axis-cx+cx.mean()),95)<1:
   scale=v;break
 if scale is None:return a.astype("B")
 maxr=(s[active].max()+2)/scale
 # Use occupied spatial bins with one-bin halo in all directions to avoid
 # materializing a nearest-neighbour query for every untouched atlas sample.
 cells=np.floor((p-p.min(0))/maxr).astype(int);dim=cells.max(0)+3;encode=lambda c:(c[:,0]*dim[1]+c[:,1])*dim[2]+c[:,2];cells+=1;near=np.unique(cells[active],axis=0);ids=set()
 for x0 in (-1,0,1):
  for y0 in (-1,0,1):
   for z0 in (-1,0,1):ids.update(encode(near+[x0,y0,z0]).tolist())
 cand=np.flatnonzero(np.isin(encode(cells),list(ids)))
 rate=grad*scale;cap=s[active].copy()
 for level in np.arange(0,np.ceil(cap.max())+1,2):
  need=cap>level+1
  if not need.any():continue
  support=cand[s[cand]<=level]
  if not support.size:continue
  dist=cKDTree(p[support]).query(p[active[need]],k=1,distance_upper_bound=(s.max()+1-level)/rate,workers=3)[0]
  cap[need]=np.minimum(cap[need],level+rate*dist)
 dst=a.copy();dst.reshape(-1,3)[idx[active]]=v0[active]-cap.round()[:,None]
 return dst.clip(0,255).astype("B")

def refine(job,cams,base,parent):
 """The caller validates the immutable mesh, references and donor. No new donor."""
 step,counts=proposed_step(job,cams,base,parent)
 return limit_step(job,parent,step),counts
