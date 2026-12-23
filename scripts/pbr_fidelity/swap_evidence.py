"""Look for reciprocal confusion between material colour families, not a particular hue.
Two directions must occupy connected interior areas and recur in independent cameras.
The score is a trigger to investigate the pair, not a semantic segmentation oracle."""
from pathlib import Path
from collections import defaultdict
import argparse,json
import numpy as np
from scipy import ndimage as nd
from PIL import Image
from material_vote import keys,rgb,chroma
def family(x):
 c=chroma(x);sat=np.ptp(x,axis=-1);ang=np.arctan2(np.sqrt(3)*(x[...,1]-x[...,2]),2*x[...,0]-x[...,1]-x[...,2])
 hue=np.floor(ang/(2*np.pi)*8+.5).astype(int)%8
 # Neutral classes distinguish near-black, midtone and light; cap sensitivity to shading.
 return np.where(sat<28,np.digitize(x.mean(-1),[83,166])+8,hue)
def evidence(cams):
 views={};support=defaultdict(list)
 for k in keys:
  if not (cams/f'{k}-ref.png').exists():continue
  old=rgb(cams/f'{k}-albedo.png');ref=rgb(cams/f'{k}-ref.png')
  uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);z=uv[:,:,2]
  mask=(uv[:,:,3]>0)&(np.asarray(Image.open(cams/f'{k}-mask.png').convert('L'))>245)
  visible=nd.binary_erosion(mask,iterations=3)&((nd.maximum_filter(z,3)-nd.minimum_filter(z,3))<.035)
  mask=visible&(abs(chroma(old)-chroma(ref)).max(-1)>29)
  a,b=family(old),family(ref);pairs={}
  for code in np.unique((a*11+b)[mask]):
   i,j=divmod(int(code),11)
   if i==j:continue
   # Neighbouring hue bins cannot establish a swap: palette/shading drift alone
   # crosses their shared boundary. Abstain rather than "repair" similar finishes.
   if i<8 and j<8 and min((i-j)%8,(j-i)%8)<=1:continue
   labels,n=nd.label(nd.binary_opening(mask&(a==i)&(b==j),iterations=2))
   largest=np.bincount(labels.ravel())[1:].max(initial=0)
   if largest<max(45,int(visible.sum()*.002)):continue
   pairs[(i,j)]=int(largest)
  recipro={str(pair):[v,pairs[pair[::-1]]] for pair,v in pairs.items() if pair[0]<pair[1] and pair[::-1] in pairs}
  for pair in recipro:support[pair].append(k)
  views[k]=recipro
 return {'views':views,'confirmed':{pair:vv for pair,vv in support.items() if len(vv)>=2}}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('cams',type=Path);print(json.dumps(evidence(p.parse_args().cams),indent=2))
