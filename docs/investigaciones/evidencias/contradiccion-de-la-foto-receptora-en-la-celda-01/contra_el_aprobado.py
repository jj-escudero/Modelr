from pathlib import Path
import numpy as np,sys,json,os
from scipy.ndimage import map_coordinates
from PIL import Image,ImageDraw
m,h,b=(Path(os.environ[k]) for k in ('M17','M15','M11'));sys.path.insert(0,str(m));from cotejo_dos_fotos import d,cam,keys,rgb,coords,sample,score
env={};exec((m/'qa.py').read_text().split("keys=['front'")[0],env);al=env['t'];best=[]
for k in keys:
 uv=np.fromfile(cam/(k+'.f32'),'<f4').reshape(512,512,4);ok=uv[:,:,3]>0;p=np.stack([uv[:,:,1]*al.shape[0]-.5,uv[:,:,0]*al.shape[1]-.5]);ar=np.stack([map_coordinates(al[:,:,i],p,order=1,mode='nearest') for i in range(3)],2);ar[~ok]=255;best.append(ar)
pics=[np.concatenate(best,axis=1),rgb(d/'control-color.png'),rgb(b/'traje/por-foto-color.png'),rgb(h/'traje/acromatico-color.png'),rgb(d/'contradiccion-color.png')]
names=['mejor','nativo','por-camara','fuente-acromatica','contradiccion'];obs=np.load(d/'emisores-y-receptores-qa.npz');doc={}
for a,k in enumerate(keys):
 for b2 in range(a+1,len(keys)):
  name=k+'_'+keys[b2];ii=obs[name];pos=obs[name+'_label'];row={}
  if not len(ii):continue
  yes=[]
  for im in pics:
   vals=np.stack([score(sample(im[:,512*i:512*(i+1)],coords(i,ii)))>0 for i in [a,b2]]);yes.append((vals==pos).sum(0))
  for grp,mask in [('naranja',pos),('sin_naranja',~pos)]:
   if not mask.any():continue
   old=yes[0][mask];row[grp]={'n':int(mask.sum()),'ambas_correctas':dict(zip(names,[int((v[mask]==2).sum()) for v in yes])),'gana_y_pierde_vs_aprobado':{n:[int((v[mask]>old).sum()),int((v[mask]<old).sum())] for n,v in zip(names[1:],yes[1:])}}
  doc[name]=row
(m/'parejas-con-aprobado.json').write_text(json.dumps(doc,indent=2))
areas=[('back',(171,13,339,124)),('top',(163,180,346,322)),('left',(233,0,321,62)),('front',(172,173,260,241)),('right',(213,172,301,240)),('bottom',(157,170,353,331))]
s=Image.new('RGB',(6*168,len(areas)*135),'#eee');dr=ImageDraw.Draw(s)
for y,(k,box) in enumerate(areas):
 i=keys.index(k);ims=[rgb(cam/(k+'-ref.png'))]+[im[:,512*i:512*(i+1)] for im in pics]
 for x,(tag,ar) in enumerate(zip(['foto']+names,ims)):
  f=Image.fromarray(np.uint8(ar)).crop(box);sc=min(163/f.width,106/f.height);f=f.resize((round(f.width*sc),round(f.height*sc)),Image.Resampling.BICUBIC);s.paste(f,(168*x+(168-f.width)//2,135*y));dr.text((168*x+4,135*y+112),k+' / '+tag,fill='black')
s.save(m/'comparacion-seis-columnas.jpg',quality=97)
