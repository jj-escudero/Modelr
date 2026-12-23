"""Reconcile local structure where the reference/mesh match survives a bidirectional
warp. Transfer guide detail, not global lighting; abstain at depth/flow discontinuities.
This is experimental, not part of production Paint."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from PIL import Image
from material_vote import keys,weights,sample,rgb

def propose(old,guide,conf,cycle,corr,geom):
 z=geom[:,:,2];vis=geom[:,:,3]>0
 dz=nd.maximum_filter(z,3)-nd.minimum_filter(z,3)
 ok=conf&(dz<.027)&vis
 oldlow=nd.gaussian_filter(old,(3,3,0));glow=nd.gaussian_filter(guide,(3,3,0))
 ref_detail=guide-glow;old_detail=old-oldlow
 # Only bounded structural differences; local mean, hue and energy remain from albedo.
 diff=(ref_detail-old_detail).clip(-45,45)
 amp=np.max(abs(diff),axis=2)
 confidence=np.clip(nd.distance_transform_edt(ok)/3,0,1)*np.clip((corr-.5)/.35,0,1)*np.clip((2.5-cycle)/1.5,0,1)
 # No transfer on flat, unrelated local material or where a coarse feature disagrees.
 confidence*=np.clip((52-abs(glow-oldlow).mean(-1))/28,0,1)
 confidence*=np.clip((amp-4)/8,0,1)
 return np.clip(old+diff,0,255),confidence
def main(job,cams,reg,base,out,face_confidence=False,hd=None):
 out.mkdir(exist_ok=False);atlas=rgb(base);idx=np.fromfile(job/'index.bin','i4');src=atlas.reshape(-1,3)[idx]
 best=np.zeros(len(idx),'f');change=np.zeros_like(src);metrics={}
 for i,k in enumerate(keys):
  if not (reg/f'{k}.npz').exists():continue
  info=np.load(reg/f'{k}.npz');guide=rgb(reg/f'{k}-ref.png');old=rgb(cams/f'{k}-albedo.png');uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4)
  pred,c=propose(old,guide,info['confidence'],info['cycle'],info['correlation'],uv)
  Image.fromarray((old+(pred-old)*c[:,:,None]).round().astype('B')).save(out/f'{k}-proposal.png')
  y,x,w=np.fromfile(job/f'obs{i}.bin','f').reshape(-1,3).T;yi=y.round().astype(int).clip(0,511);xi=x.round().astype(int).clip(0,511)
  # Bake weights include cos(angle)^6; this is a ranking weight, not a
  # probability that a correctly registered pixel should be almost transparent.
  facing=np.power(np.maximum(w/weights[i],0),1/6)
  scale=np.clip((facing-.40)/.38,0,1) if face_confidence else w/weights[i]
  s=scale*c[yi,xi]*(abs(src-old[yi,xi]).max(-1)<35)
  win=s>best;best[win]=s[win];change[win]=sample(pred-old,y[win],x[win])
  if hd is not None and win.any():
   # Sample the original higher resolution guide only once, directly at each
   # visible atlas texel, using the validated displacement in 512 camera space.
   refhd=rgb(hd/f'{k}-ref.png');H=len(refhd)
   flow=info['flow'];yw,xw=y[win],x[win]
   warped=np.stack([yw,xw])+np.stack([nd.map_coordinates(ch,[yw,xw],order=1,mode='nearest') for ch in flow])
   high=sample(refhd,warped[0]*(H-1)/511,warped[1]*(H-1)/511)
   low=sample(nd.gaussian_filter(guide,(3,3,0)),yw,xw)
   background=sample(nd.gaussian_filter(old,(3,3,0)),yw,xw)
   change[win]=np.clip(high-low+background-src[win],-52,52)
  metrics[k]=int((c>.4).sum())
 blend=best.clip(0,1)
 atlas.reshape(-1,3)[idx]=np.clip(src+change*blend[:,None],0,255)
 Image.fromarray(atlas.round().astype('B')).save(out/'albedo.png')
 for k in keys:
  uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);im=sample(atlas,uv[:,:,1]*2047,uv[:,:,0]*2047);im[uv[:,:,3]==0]=255
  Image.fromarray(im.round().astype('B')).save(out/f'{k}-albedo.png')
 (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['job','cams','reg','base','out']:p.add_argument(k,type=Path)
 p.add_argument('--face-confidence',action='store_true')
 p.add_argument('--hd',type=Path)
 main(**vars(p.parse_args()))
