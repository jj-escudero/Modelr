"""Eval-only cross sections of the rear legs. Not a repair mask or production logic.
Each reference/camera uses its own silhouette to avoid mixing outlines."""
from pathlib import Path
import numpy as np,json,sys
from PIL import Image,ImageDraw
from scipy import ndimage as nd
from material_vote import rgb,sample
cams,job,base,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=False)
uv=np.fromfile(cams/'back.f32','f').reshape(512,512,4);mask=uv[:,:,3]>0
guide_mask=np.asarray(Image.open(cams/'back-mask.png').convert('L'))>245
imgs={'Guia':(rgb(cams/'back-ref.png'),guide_mask),'Base':(rgb(cams/'back-albedo.png'),mask),'Decoder':(rgb(job/'original2.png'),mask)}
for label,p in [('Bake',job/'bake0.png'),('Final',base)]:
 a=rgb(p);imgs[label]=(sample(a,uv[:,:,1]*2047,uv[:,:,0]*2047),mask)
sheet=Image.new('RGB',(240*len(imgs),245),'white');draw=ImageDraw.Draw(sheet);summary={}
for i,(k,(a,m)) in enumerate(imgs.items()):
 ys,xs=np.where(m);y0,y1=ys.min(),ys.max();stats=[[],[]];lines=[];gray=a.mean(2)
 for y in range(int(y0+(y1-y0)*.81),int(y0+(y1-y0)*.925)):
  cc,n=nd.label(m[y]);runs=[np.flatnonzero(cc==j) for j in range(1,n+1) if (cc==j).sum()>16]
  if len(runs)!=2:continue
  for j,run in enumerate(runs):
   lo,hi=run[[0,-1]];t=(run-lo)/(hi-lo);t=t if j==1 else 1-t
   center=run[(t>.43)&(t<.62)];inside=run[(t>.10)&(t<.24)]
   if len(center)==0 or len(inside)==0:continue
   stats[j].append(np.median(gray[y,center])-np.median(gray[y,inside]));lines.append((y,inside[len(inside)//2],center[len(center)//2]))
 a=a.copy();a[~m]=237
 for y,x,c in lines[::10]:a[y,x]=[255,0,150];a[y,c]=[0,215,255]
 im=Image.fromarray(a.clip(0,255).astype('B'));box=(136,349,376,489)
 sheet.paste(im.crop(box),(i*240,25));draw.text((i*240+2,5),k,fill='black')
 summary[k]=[{'n':len(v),'center_minus_inside':round(float(np.median(v)),2)} for v in stats]
 draw.text((i*240+2,175),str([z['center_minus_inside'] for z in summary[k]]),fill='black')
sheet.crop((0,0,sheet.width,199)).save(out/'piernas.jpg',quality=95);(out/'informe.json').write_text(json.dumps(summary,indent=2))
