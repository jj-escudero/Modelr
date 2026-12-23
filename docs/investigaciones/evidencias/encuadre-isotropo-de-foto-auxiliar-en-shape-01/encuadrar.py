from pathlib import Path
import numpy as np,json,hashlib,os
from PIL import Image,ImageDraw
m,h=(Path(os.environ[k]) for k in ('M21','M18'));im=Image.new('RGB',(3*2*150,195*3),'white');dr=ImageDraw.Draw(im)
def bbox(mask):
 y,x=np.where(mask);return np.array([x.min(),y.min()]),np.array([x.max(),y.max()])
def cp(a,w,x,y):
 out=np.zeros((512,512),bool);x1,y1=max(x,0),max(y,0);x2,y2=min(x+w,512),min(y+w,512);out[y1:y2,x1:x2]=a[y1-y:y2-y,x1-x:x2-x];return out
for row,k in enumerate(['orco','traje','robot']):
 p=m/k;p.mkdir(exist_ok=True);md=json.loads((h/k/'procedencia.json').read_text());cap=Path(md['cap']);doc={};sp={}
 for v in md['refs']:
  f=cap/(v+'.png');a=Image.open(f).convert('RGBA').getchannel('A');assert a.width==a.height
  native=np.array(a.resize((512,512),Image.Resampling.BICUBIC))>245;geo=(np.fromfile(cap/(v+'-p.f32'),'<f4').reshape(512,512,3)<.99999).any(2);lo,hi=bbox(native);u,b=bbox(geo);w=round(512*max(b-u+1)/max(hi-lo+1))
  x,y=np.rint((b+u+1)/2-w/512*(hi+lo+1)/2).astype(int);w,x,y=(512,0,0) if v=='front' else (w,int(x),int(y));sp[v]=[w,x,y]
  fit=cp(np.array(a.resize((w,w),Image.Resampling.BICUBIC))>245,w,x,y)
  iou=lambda a:round((a&geo).sum()/(a|geo).sum(),5);doc[v]={'antes':iou(native),'despues':iou(fit),'ancho_xy':sp[v]}
  if v in ['left','back','right']:
   for j,mask in enumerate([native,fit]):
    col=2*['left','back','right'].index(v)+j;s=np.stack([mask*150,geo*180,mask*100],2).astype('B')
    pic=Image.fromarray(s).resize((146,146));im.paste(pic,(col*150,row*195));dr.text((col*150,row*195+149),k+' '+v+' '+['orig.','fuente'][j],fill='black');dr.text((col*150,row*195+165),'IoU %.3f'%iou(mask),fill='black')
 (p/'transformadas.json').write_text(json.dumps(sp,indent=2));(p/'siluetas.json').write_text(json.dumps(doc,indent=2))
im.save(m/'encuadre-real.jpg',quality=95)
