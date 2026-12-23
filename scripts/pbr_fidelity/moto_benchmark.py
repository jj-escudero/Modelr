"""Fixed evaluation fixtures for Vector Cobalto; never used by the repair estimators.
Input: same-camera decoder tiles or unlit re-renders. Scores on opaque shared surfaces.
Limited ROIs for panel/spokes/seat; line metric allows small pose disagreement, so review images too."""
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from PIL import Image,ImageDraw
from material_vote import rgb
import argparse,json
def bench(cams,images,out,decoder=False):
 def get(k,i):return rgb(images/(f'original{i}.png' if decoder else f'{k}-albedo.png'))
 stats={};sheet=Image.new('RGB',(960,2*235),'white')
 for i,k in [(1,'left'),(3,'right')]:
  ref=rgb(cams/f'{k}-ref.png');old=get(k,i);uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4)
  fg=(uv[:,:,3]>0)&(np.asarray(Image.open(cams/f'{k}-mask.png').convert('L'))>245)
  fg=nd.binary_erosion(fg,iterations=2)
  y,x=np.indices(fg.shape);xx=x if i==1 else 511-x
  criterion=lambda a:(a[:,:,2]-a[:,:,0]>32)&(a[:,:,2]-a[:,:,1]>20)
  refblue=criterion(ref);blue=criterion(old)
  panel=nd.binary_erosion(fg&refblue,iterations=3)&(xx>145)&(xx<350)&(y>210)&(y<330)
  spoke=fg&(~refblue)&(np.ptp(ref,axis=-1)<24)&(ref.mean(-1)>24)&(ref.mean(-1)<125)&((((xx-90)**2+(y-305)**2)<53**2)|(((xx-415)**2+(y-305)**2)<53**2))
  copper=lambda a:(a[:,:,0]-a[:,:,2]>45)&(a[:,:,0]-a[:,:,1]>19)&(a[:,:,1]-a[:,:,2]>6)
  trace=fg&copper(ref)&(xx>105)&(xx<315)&(y>166)&(y<244)
  nearby=nd.maximum_filter(copper(old)&(uv[:,:,3]>0),size=9)
  spill=fg&(xx>310)&(xx<421)&(y>276)&(y<321)&(np.ptp(ref,axis=2)<19)
  metrics={}
  for label,valid,hit in [('panel_blue',panel,blue),('spokes_blue_wrong',spoke,blue),('guide_copper_nearby',trace,nearby),('swingarm_warm_wrong',spill,copper(old))]:
   metrics[label]={'matched':int((valid&hit).sum()),'total':int(valid.sum()),'fraction':round(float(hit[valid].mean()),4) if valid.any() else None}
  stats[k]=metrics
  im=Image.fromarray(old.astype('B'));im.thumbnail((480,220));sheet.paste(im,((i//2)*480,0))
 a=get('top',4).mean(-1)
 stats['seat']={'dots_gt120':int((a[167:183,237:276]>120).sum()),'lettering_gt40':int((a[202:230,232:279]>40).sum())}
 out.write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['cams','images','out']:p.add_argument(k,type=Path)
 p.add_argument('--decoder',action='store_true');bench(**vars(p.parse_args()))
