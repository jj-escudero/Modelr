from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,os,json
o=Path(os.environ['M8']);qa=o/'qa';keys='front left back right top bottom'.split()
stages=['foto','mejor','control','cruce']
sheet=Image.new('RGB',(4*270,6*166),'#efefef');dr=ImageDraw.Draw(sheet)
doc={}
for i,k in enumerate(keys):
 uv=np.fromfile(qa/'control'/(k+'.f32'),'f').reshape(512,512,4);ok=uv[:,:,3]>0
 y,x=np.where(ok);bx=(x.min(),y.min(),x.max()+1,y.max()+1)
 # Bound the frontal shoulder + badge; other crops take entire visible width at consistent torso height, or axial apparatus.
 box=tuple(int(z) for z in (bx[0],bx[1]+.16*np.ptp(y),bx[2],bx[1]+.44*np.ptp(y))) if i<4 else bx
 for j,st in enumerate(stages):
  im=Image.open(qa/st/(k+'-albedo.png')).convert('RGB');im=im.crop(box);im.thumbnail((262,140));sheet.paste(im,(j*270+(270-im.width)//2,i*166));dr.text((j*270+5,i*166+142),k+' / '+st,fill='black')
 a,b=[np.array(Image.open(qa/st/(k+'-albedo.png')).convert('RGB'),dtype='f') for st in stages[-2:]];delta=abs(a-b).mean(2);doc[k]={'foreground':int(ok.sum()),'mean-absolute-rgb-per-pixel-quantiles':np.percentile(delta[ok],[50,95,99,100]).tolist(),'over8':int((delta[ok]>8).sum())}
sheet.save(qa/'seis-camaras.jpg',quality=96)
for tag in ['color','mr']:
 a,b=[np.array(Image.open(o/'robot'/(s+'-'+tag+'.png')).convert('RGB'),dtype='f') for s in stages[-2:]]
 doc[tag]={k:float(abs(a-b)[:,512*i:512*(i+1)].mean()) for i,k in enumerate(keys)}
(qa/'cambio.json').write_text(json.dumps(doc,indent=2))
