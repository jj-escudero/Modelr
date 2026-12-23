"""Repair finish only when a compact rejected colour marking also has its OWN
co-located scalar PBR outlier, with a homogeneous ring of stable finish. Never infer
MR from RGB brightness. Preserve independent channel detail and the unused R byte."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from material_vote import keys,weights,sample,rgb
import argparse,json
def proposal(mr,mark,z,valid):
 result=mr.copy();score=np.zeros(mr.shape,'f');labels,_=nd.label(nd.binary_dilation(mark,iterations=2))
 for i,b in enumerate(nd.find_objects(labels),1):
  if b is None:continue
  sl=tuple(slice(max(0,s.start-10),min(s.stop+10,mark.shape[j])) for j,s in enumerate(b))
  region=(labels[sl]==i)&mark[sl]
  ext=nd.binary_dilation(region,iterations=2)
  ring=nd.binary_dilation(region,iterations=6)&~ext&valid[sl]
  if ring.sum()<16 or np.quantile(z[sl][ring],.9)-np.quantile(z[sl][region],.1)>.035:continue
  for c in [1,2]:
   f=mr[sl][:,:,c];center=np.median(f[ring]);delta=abs(f-center)
   if np.quantile(delta[ring],.9)>13:continue
   core=region&(delta>26)
   if core.sum()<4 or core.sum()<.14*region.sum():continue
   # An independent edge that continues outside the marking is not an enclosed outlier.
   lab,_=nd.label((delta>18)&valid[sl]);ids=np.unique(lab[core]);ids=ids[ids>0]
   for tag in ids:
    comp=lab==tag
    if (comp&ext).sum()<.86*comp.sum():continue
    allowed=comp&ext
    result[sl][:,:,c][allowed]=center;score[sl][:,:,c][allowed]=1
 return result,score
def main(job,cams,marks,out):
 idx=np.fromfile(job/'index.bin','i4');mr=rgb(job/'mr.png');src=mr.reshape(-1,3)[idx];best=np.zeros_like(src);target=src.copy()
 for i,k in enumerate(keys):
  uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);mark=np.asarray(Image.open(marks/f'{k}-marks.png').convert('L'))>0
  z=uv[:,:,2];vis=(uv[:,:,3]>0)&((nd.maximum_filter(z,3)-nd.minimum_filter(z,3))<.035)
  im=sample(mr,uv[:,:,1]*2047,uv[:,:,0]*2047);cand,flag=proposal(im,mark,z,vis)
  y,x,w=np.fromfile(job/f'obs{i}.bin','f').reshape(-1,3).T;yi=y.round().astype(int).clip(0,511);xi=x.round().astype(int).clip(0,511)
  s=w[:,None]/weights[i]*flag[yi,xi]*(abs(src-cand[yi,xi])>16)*((src-cand[yi,xi])*(im[yi,xi]-cand[yi,xi])>0)
  win=s>best;best[win]=s[win];target[win]=cand[yi,xi][win]
 edited=best>.10;mr.reshape(-1,3)[idx]=np.where(edited,target,src)
 if out.exists():raise FileExistsError(out)
 Image.fromarray(mr.round().astype('B')).save(out)
 print('accepted R/G/B texels:',edited.sum(axis=0).tolist())
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['job','cams','marks','out']:p.add_argument(k,type=Path)
 main(**vars(p.parse_args()))
