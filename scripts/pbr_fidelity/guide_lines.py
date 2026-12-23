"""Experimental paired-flank line transfer: find missing narrow contrast in references,
require a homogeneous material on either side in BOTH images. Refuse uncertain depths.
This is a distinct hypothesis from interpolating between arbitrary similar endpoints."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from material_vote import rgb,sample,weights,keys
import argparse,json
def detect(ref,old,valid,z,material_only=False,lighting_veto=False):
 # Compare two flanks along each possible normal to the stroke. Local contrast
 # relative to the surrounding material avoids copying baked-in lighting wholesale.
 best=np.zeros(z.shape,'f'); dest=old.copy()
 yr=ref.mean(-1);yo=old.mean(-1)
 for radius in (3,6,9):
  for ang in np.arange(8)*np.pi/8:
   off=(round(radius*np.sin(ang)),round(radius*np.cos(ang)))
   shift=lambda a,d:np.roll(a,(d*off[0],d*off[1]),(0,1))
   l=shift(ref,1);r=shift(ref,-1);lo=shift(old,1);ro=shift(old,-1)
   # Narrow dark stroke with matching shoulders (mirroring lum signs works for light strokes).
   bg=(l+r)/2;bg0=(lo+ro)/2; change=ref-bg; contrast=abs(change.mean(-1))
   flank=abs(l-r).max(-1);observed=abs(lo-ro).max(-1)
   coherent=valid&shift(valid,1)&shift(valid,-1)&(abs(shift(z,1)-shift(z,-1))<.020)
   # Distinguish a missing detail on an agreed base from a displaced part.
   base_agreement=abs(bg-bg0).mean(-1)
   d=old-bg0
   missing=np.maximum(0,(change-d).mean(-1)*np.sign(change.mean(-1)))
   match=coherent&(flank<28)&(observed<32)&(base_agreement<43)&(abs(d).max(-1)<28)&(contrast>28)&(missing>.65*contrast)
   if material_only:
    # Illumination edges often differ in brightness but preserve chromaticity.
    # Require a changed channel balance relative to each flank; no named colors.
    chroma_change=change-change.mean(-1,keepdims=True)
    match&=(np.ptp(chroma_change,axis=-1)>28)
   score=np.clip((contrast-21)/40,0,1)*np.clip(1-flank/38,0,1)*np.clip(1-observed/44,0,1)*match
   win=score>best
   dest[win]=np.clip((bg0+change)[win],0,255);best[win]=score[win]
 # Require a resolved, continuous feature. Broad compact blobs do not qualify.
 groups,n=nd.label(best>.22,structure=np.ones((3,3))); keep=np.zeros(n+1,bool)
 for i,b in enumerate(nd.find_objects(groups),1):
  if b is None:continue
  rows,cols=np.where(groups[b]==i)
  if len(rows)<12:continue
  eig=np.linalg.eigvalsh(np.cov(np.stack((rows,cols))))
  keep[i]=eig[1]>21 and eig[1]>5*max(eig[0],.1)
  if lighting_veto and keep[i]:
   pad=tuple(slice(max(0,t.start-6),min(valid.shape[j],t.stop+6)) for j,t in enumerate(b))
   region=groups[pad]==i
   ring=nd.binary_dilation(region,iterations=5)&~nd.binary_dilation(region,iterations=2)&valid[pad]
   if ring.sum()<12:keep[i]=False;continue
   c=np.median(ref[pad][region],axis=0);bg=np.median(ref[pad][ring],axis=0)
   # Two null hypotheses: neutral attenuation or a neutral reflection on the same pigment.
   # In either case transferring it to base colour would double-count lighting.
   gain=np.dot(c,bg)/max(1,np.dot(bg,bg))
   vec=255-bg;spec=np.clip(np.dot(c-bg,vec)/max(1,np.dot(vec,vec)),0,1)
   residual=min(np.max(abs(c-bg*gain)),np.max(abs(c-(bg+spec*vec))))
   if residual<16:keep[i]=False
 best*=keep[groups]
 return best,dest
def filtered_target(y,x,s,d,old,z,src):
 # Filter premultiplied confidence and colour using the four real texel footprints.
 # Disagreeing source colour or depth cannot contribute, even across a shared UV neighbourhood.
 y0=np.floor(y).astype(int);x0=np.floor(x).astype(int);dy=y-y0;dx=x-x0
 yc=y.round().astype(int).clip(0,511);xc=x.round().astype(int).clip(0,511);zc=z[yc,xc]
 total=np.zeros(len(y),'f');target=np.zeros_like(src)
 for v in (0,1):
  for u in (0,1):
   iy=(y0+v).clip(0,511);ix=(x0+u).clip(0,511)
   conf=s[iy,ix]*(dy if v else 1-dy)*(dx if u else 1-dx)
   conf*=((abs(z[iy,ix]-zc)<.02)&(abs(src-old[iy,ix]).max(1)<30))
   total+=conf;target+=conf[:,None]*d[iy,ix]
 return total,target/np.maximum(total[:,None],1e-8)
def main(cams,out,job=None,base=None,material_only=False,lighting_veto=False,subpixel=False):
 out.mkdir(exist_ok=False);stats={}
 if job:
  atlas=rgb(base);idx=np.fromfile(job/'index.bin','i4');src=atlas.reshape(-1,3)[idx]
  best=np.zeros(len(idx),'f');target=src.copy()
 for i,k in enumerate(keys):
  if not (cams/f'{k}-ref.png').exists():continue
  ref=rgb(cams/f'{k}-ref.png');old=rgb(cams/f'{k}-albedo.png')
  uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);z=uv[:,:,2]
  valid=(uv[:,:,3]>0)&(np.asarray(Image.open(cams/f'{k}-mask.png').convert('L'))>245)
  valid=nd.distance_transform_edt(valid & ((nd.maximum_filter(z,3)-nd.minimum_filter(z,3))<.035))>2
  s,d=detect(ref,old,valid,z,material_only,lighting_veto)
  Image.fromarray((s*255).astype('B')).save(out/f'{k}-mask.png')
  v=old+(d-old)*np.clip(s*2,0,1)[:,:,None]
  Image.fromarray(v.round().astype('B')).save(out/f'{k}-proposal.png');stats[k]=int((s>0).sum())
  if not job:continue
  y,x,w=np.fromfile(job/f'obs{i}.bin','f').reshape(-1,3).T
  yi=y.round().astype(int).clip(0,511);xi=x.round().astype(int).clip(0,511)
  if subpixel:
   # Skip unrelated texels before gathering four neighbours.
   rr=np.flatnonzero((w>0)&(nd.maximum_filter(s,3)[yi,xi]>0))
   conf,col=filtered_target(y[rr],x[rr],s,d,old,z,src[rr])
   score=conf*w[rr]/weights[i];win=score>best[rr];idxw=rr[win];best[idxw]=score[win];target[idxw]=col[win]
  else:
   score=s[yi,xi]*w/weights[i]*(abs(src-old[yi,xi]).max(-1)<30)
   win=score>best;best[win]=score[win];target[win]=d[yi[win],xi[win]]
 if job:
  blend=np.clip(best*2.7,0,1)
  atlas.reshape(-1,3)[idx]=src+blend[:,None]*(target-src)
  Image.fromarray(atlas.round().astype('B')).save(out/'albedo.png')
  for k in keys:
   uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);pred=sample(atlas,uv[:,:,1]*2047,uv[:,:,0]*2047);pred[uv[:,:,3]==0]=255
   Image.fromarray(pred.round().astype('B')).save(out/f'{k}-albedo.png')
 (out/'metrics.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['cams','out']:p.add_argument(k,type=Path)
 for k in ['job','base']:p.add_argument('--'+k,type=Path)
 p.add_argument('--material-only',action='store_true')
 p.add_argument('--lighting-veto',action='store_true');p.add_argument('--subpixel',action='store_true')
 main(**vars(p.parse_args()))
