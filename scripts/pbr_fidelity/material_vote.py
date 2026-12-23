"""Experimental, not app code. Only transfer chroma where a visible reference differs
consistently from the archived albedo around the projected point. Does not touch MR.
Uses the application's sparse per-texel visibility observations, not UV neighbours."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
keys=['front','left','back','right','top','bottom']
weights=[1,.1,.5,.1,.05,.05]
def rgb(f):return np.array(Image.open(f).convert('RGB'),dtype='f')
def sample(a,y,x):return np.stack([nd.map_coordinates(ch,[y,x],order=1,mode='nearest',prefilter=False) for ch in a.transpose(2,0,1)],-1)
def chroma(a):return a-a.mean(axis=-1,keepdims=True)
def main(job,cams,basefile,out,coherent=False,desaturate_consensus=False,confirmed_pairs=False,camera_veto=False):
 out.mkdir(exist_ok=False)
 base=rgb(basefile);flat=base.reshape(-1,3)
 idx=np.fromfile(job/'index.bin',np.int32)
 best=np.zeros(len(idx),'f'); vote=np.zeros((len(idx),3),'f')
 if confirmed_pairs:
  from swap_evidence import evidence,family
  from ast import literal_eval
  allowed={tuple(literal_eval(pair)):set(vv) for pair,vv in evidence(cams)['confirmed'].items()}
 for i,k in enumerate(keys):
  if confirmed_pairs and not any(k in vv for vv in allowed.values()):continue
  obs=np.fromfile(job/f'obs{i}.bin','f').reshape(-1,3)
  assert len(obs)==len(idx)
  y,x,w=obs.T; ref=rgb(cams/f'{k}-ref.png');old=rgb(cams/f'{k}-albedo.png')
  uvz=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4); z=uvz[:,:,2]
  ok=(uvz[:,:,3]>0)&(np.array(Image.open(cams/f'{k}-mask.png').convert('L'))>245)
  # Exclude both sides of silhouette/depth jumps and uncertain material boundaries.
  stable=ok & ((nd.maximum_filter(z,3)-nd.minimum_filter(z,3))<.035)
  delta=chroma(ref)-chroma(old)
  avg=np.stack([nd.uniform_filter(v,7) for v in delta.transpose(2,0,1)],axis=-1)
  spread=np.sqrt(nd.uniform_filter(((delta-avg)**2).mean(-1),7).clip(0))
  signal=np.max(abs(avg),axis=-1)
  conf=np.clip((signal-18)/20,0,1)*np.clip((signal-2*spread)/np.maximum(signal,1),0,1)*np.clip((nd.distance_transform_edt(stable)-1)/3,0,1)
  if confirmed_pairs:
   a,b=family(old),family(ref)
   permit=np.zeros(a.shape,bool)
   for (u,v),vv in allowed.items():
    if k in vv: permit|=((a==u)&(b==v))|((a==v)&(b==u))
   conf*=permit
  yi=np.clip(y.round().astype(int),0,511);xi=np.clip(x.round().astype(int),0,511)
  target=ref
  if coherent:
   # Grow evidence within the same generated material, rather than moving its boundary
   # to the reference contour. A clipped lookup never creates evidence in background.
   from scipy.spatial import cKDTree
   seed=conf>.65
   yy,xx=np.indices(ok.shape)
   if seed.any():
    features=np.concatenate([yy[:,:,None]/10,xx[:,:,None]/10,old/12,z[:,:,None]/.025],axis=-1)
    dist,ix=cKDTree(features[seed]).query(features[uvz[:,:,3]>0],distance_upper_bound=1.6)
    domain=uvz[:,:,3]>0
    use=np.isfinite(dist)
    support=np.zeros(ok.shape,'f'); inferred=ref.copy()
    dst=np.flatnonzero(domain)[use];src=np.flatnonzero(seed)[ix[use]]
    support.flat[dst]=np.minimum(.92,1-dist[use]/4)*conf.flat[src]
    inferred.reshape(-1,3)[dst]=ref.reshape(-1,3)[src]
    win=support>conf
    conf=np.maximum(conf,support);target=np.where(win[:,:,None],inferred,ref)
   # Small generated high-contrast islands absent in an otherwise flat reference.
   # Reject elongated edges; require the nearby generated background and guide to agree.
   lum=old.mean(-1); rlum=ref.mean(-1); median=nd.median_filter(lum,9)
   resid=abs(lum-median); flatref=(nd.maximum_filter(rlum,9)-nd.minimum_filter(rlum,9))<12
   anomalous=(resid>25)&flatref&stable&(abs(median-rlum)<32)
   labels,nlabels=nd.label(anomalous)
   for label,box in enumerate(nd.find_objects(labels),1):
    if box is None:continue
    h,ww=(v.stop-v.start for v in box)
    if max(h,ww)>18 or max(h,ww)>5*min(h,ww):continue
    region=labels[box]==label
    if region.sum()<3:continue
    conf[box][region]=1;target[box][region]=ref[box][region]
  s=w/weights[i]*conf[yi,xi]
  take=s>best
  vote[take]=sample(target,y[take],x[take]);best[take]=s[take]
 # Avoid annular halo at margins: interpolate in RGB and retain depth/angle falloff.
 alpha=np.clip((best-.075)/.40,0,1)
 if desaturate_consensus:
  # Transfer a missing neutral finish only to nearby surface points that carried the
  # same strongly chromatic material. Neutral→colour is deliberately not propagated.
  # Work in 3D rather than crossing atlas padding. Reject ambiguous donor colours.
  from scipy.spatial import cKDTree
  pos=np.fromfile(job/'pos.bin','f').reshape(-1,3)
  old=flat[idx]; sat=np.ptp(old,axis=-1); new_sat=np.ptp(vote,axis=-1)
  seed=(alpha>.85)&(sat>55)&(new_sat<.35*sat)
  if seed.any():
   ids=np.flatnonzero(seed)[::6]
   def desc(rows):return np.concatenate([pos[rows]/.027,old[rows]/22],axis=1)
   tree=cKDTree(desc(ids))
   queries=np.flatnonzero((sat>55)&(alpha<.98))
   for group in np.array_split(queries,max(1,len(queries)//30000)):
    if not len(group):continue
    ds,ii=tree.query(desc(group),k=7,distance_upper_bound=1.6)
    ok=np.isfinite(ds[:,-1]); rows=group[ok]; nearest=ids[ii[ok]]
    if not len(rows):continue
    donors=vote[nearest]; med=np.median(donors,axis=1)
    agree=np.max(abs(donors-med[:,None,:]),axis=(1,2))<24
    rows=rows[agree];vote[rows]=med[agree];alpha[rows]=1
  # Confidently well-observed surfaces alone participate; other materials keep V1.
 if camera_veto:
  # Reject a transfer visible on another well-observed face if its guide actually
  # supports the original local colour; absence of evidence is not a veto.
  for i,k in enumerate(keys):
   if not (cams/f'{k}-ref.png').exists():continue
   uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);z=uv[:,:,2]
   m=(uv[:,:,3]>0)&(np.asarray(Image.open(cams/f'{k}-mask.png').convert('L'))>245)
   safe=nd.distance_transform_edt(m & ((nd.maximum_filter(z,3)-nd.minimum_filter(z,3))<.035))>2
   ref=rgb(cams/f'{k}-ref.png')
   y,x,w=np.fromfile(job/f'obs{i}.bin','f').reshape(-1,3).T
   yy=y.round().astype(int).clip(0,511);xx=x.round().astype(int).clip(0,511)
   check=(alpha>0)&safe[yy,xx]&(w/weights[i]>.20)
   dd=np.flatnonzero(check);guide=ref[yy[dd],xx[dd]]
   orig=flat[idx[dd]]
   e0=abs(chroma(orig)-chroma(guide)).mean(-1);e1=abs(chroma(vote[dd])-chroma(guide)).mean(-1)
   veto=(e0<13)&(e1-e0>18)&(abs(orig.mean(-1)-guide.mean(-1))<55)
   alpha[dd[veto]]=0
 new=flat.copy();new[idx]=flat[idx]+alpha[:,None]*(vote-flat[idx]);new=new.reshape(base.shape).round().astype('B')
 Image.fromarray(new).save(out/'albedo.png')
 metrics={'surface_texels':len(idx),'changed_gt16':int((abs(new.astype('f')-base).max(-1)>16).sum()),'views':{}}
 for k in keys:
  uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4); u,v=uv[:,:,:2].transpose(2,0,1)
  pred=sample(new,v*2047,u*2047);pred[uv[:,:,3]==0]=255
  Image.fromarray(pred.round().astype('B')).save(out/f'{k}-albedo.png')
  pred0=sample(base,v*2047,u*2047)
  ok=(uv[:,:,3]>0)&(np.asarray(Image.open(cams/f'{k}-mask.png').convert('L'))>240)
  if not (cams/f'{k}-ref.png').exists():continue
  ref=rgb(cams/f'{k}-ref.png')
  metrics['views'][k]={'aligned_chroma_mae':[float(abs(chroma(im)-chroma(ref))[ok].mean()) for im in [pred0,pred]]}
 (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['job','cams','basefile','out']:p.add_argument(k,type=Path)
 p.add_argument('--coherent',action='store_true')
 p.add_argument('--desaturate-consensus',action='store_true')
 p.add_argument('--confirmed-pairs',action='store_true')
 p.add_argument('--camera-veto',action='store_true')
 main(**vars(p.parse_args()))
