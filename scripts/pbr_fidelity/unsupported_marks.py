"""Experimental reference-vetoed removal of small, enclosed modulation on smooth materials.
Both polarities. RGB donors are from the same rendered surface, never copied from drawings.
An annotation is not needed to run it. Evaluation ROIs must not enter this estimator."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy import ndimage as nd
from PIL import Image
from material_vote import keys,weights,rgb,sample

def find_marks(old,ref,depth,mask,robust=False,protect_lines=False):
 valid=(depth!=0)&mask
 smooth=nd.distance_transform_edt(valid & ((nd.maximum_filter(depth,3)-nd.minimum_filter(depth,3))<.022))>3
 yval=old.mean(-1); g=ref.mean(-1)
 # Search for a nearby witness to the feature, allowing for reference registration error.
 # High frequency guide response, not absolute guide brightness, drives the veto.
 evidence=np.maximum.reduce([abs(g-nd.median_filter(g,5)),abs(g-nd.median_filter(g,11))])
 witness=nd.maximum_filter(evidence,13)
 out=old.copy();score=np.zeros(yval.shape,'f'); records=[]
 for sign in [1,-1]:
  y=yval*sign
  bg=nd.grey_opening(y,size=(13,13))
  diff=y-bg
  labels,_=nd.label((diff>16)&smooth)
  for n,b in enumerate(nd.find_objects(labels),1):
   if b is None:continue
   h,w=[s.stop-s.start for s in b]
   if protect_lines and max(h,w)>4*min(h,w):continue
   if max(h,w)>(48 if robust else 28) or h*w<4:continue
   sl=tuple(slice(max(0,s.start-8),min(y.shape[i],s.stop+8)) for i,s in enumerate(b))
   label=labels[sl]==n
   if label.sum()<3:continue
   peak=np.quantile(diff[sl][label],.85)
   if peak<36:continue
   core=nd.binary_dilation(label,iterations=1)
   ring=nd.binary_dilation(core,iterations=4)&~core & smooth[sl]&(diff[sl]<12)
   if ring.sum()<max(12,core.sum()*.35) or not np.all(smooth[sl][core]):continue
   col=np.median(old[sl][ring],axis=0)
   if np.quantile(abs(old[sl][ring]-col).max(-1),.85)>18:continue
   if np.ptp(depth[sl][core|ring])>.025:continue
   if robust:
    # Veto on coherent support for the mark, not a single nearby guide edge
    # (one edge pixel within the search radius vetoed an entire enclosed spot).
    if np.median(witness[sl][label])>min(23,peak*.36):continue
   elif np.max(witness[sl][label])>min(18,peak*.30):continue
   # Only erase deviations in the detected direction, never an intervening contour.
   take=core&((y[sl]-sign*col.mean())>8)
   score[sl][take]=1;out[sl][take]=col
   records.append([b[0].start,b[1].start,int(take.sum())])
 return out,score,records,evidence

def run(cams,out,job=None,basefile=None,robust=False,protect_lines=False):
 out.mkdir(exist_ok=False)
 if job is not None:
  base=rgb(basefile);idx=np.fromfile(job/'index.bin','i4'); source=base.reshape(-1,3)[idx]
  best=np.zeros(len(idx),'f');target=source.copy(); contradict=best.copy()
 stats={}
 for i,k in enumerate(keys):
  refp=cams/f'{k}-ref.png'
  if not refp.exists():continue
  old=rgb(cams/f'{k}-albedo.png');ref=rgb(refp);uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4)
  mask=np.asarray(Image.open(cams/f'{k}-mask.png').convert('L'))>245
  z=np.where(uv[:,:,3]>0,uv[:,:,2],0)
  cand,score,records,evidence=find_marks(old,ref,z,mask,robust,protect_lines)
  Image.fromarray(cand.astype('B')).save(out/f'{k}-proposal.png')
  Image.fromarray((score*255).astype('B')).save(out/f'{k}-marks.png')
  stats[k]={'groups':len(records),'pixels':int(score.sum())}
  if job is None:continue
  y,x,w=np.fromfile(job/f'obs{i}.bin','f').reshape(-1,3).T
  w=w/weights[i]; yi=y.round().astype(int).clip(0,511);xi=x.round().astype(int).clip(0,511)
  s=w*score[yi,xi]
  # Retain sharp texture boundaries: sampled atlas colour has to match the diagnosed outlier.
  oldp=old[yi,xi]; newp=cand[yi,xi]
  d=oldp-newp
  mix=np.sum((source-newp)*d,axis=1)/np.maximum((d*d).sum(-1),1)
  error=np.max(abs(source-newp-mix[:,None]*d),axis=1)
  s*=(mix>.16)&(mix<2.8)&(error<23)
  take=s>best;best[take]=s[take];target[take]=newp[take]
  # A visible high-frequency feature in another guide is evidence against erasure.
  contradict=np.maximum(contradict,w*mask[yi,xi]*(nd.maximum_filter(evidence,5)[yi,xi]>24))
 if job is not None:
  take=(best>.10)&(best>2*contradict)
  base.reshape(-1,3)[idx[take]]=target[take]
  Image.fromarray(base.astype('B')).save(out/'albedo.png')
  stats['atlas_edited']=int(take.sum())
  for k in keys:
   uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4)
   im=sample(base,uv[:,:,1]*2047,uv[:,:,0]*2047);im[uv[:,:,3]==0]=255
   Image.fromarray(im.round().astype('B')).save(out/f'{k}-albedo.png')
 (out/'metrics.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['cams','out']:p.add_argument(k,type=Path)
 for k in ['job','basefile']:p.add_argument('--'+k,type=Path)
 p.add_argument('--robust',action='store_true')
 p.add_argument('--protect-lines',action='store_true')
 run(**vars(p.parse_args()))
