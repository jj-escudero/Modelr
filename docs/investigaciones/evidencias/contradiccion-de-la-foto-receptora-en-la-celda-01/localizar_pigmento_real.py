from pathlib import Path
import numpy as np,sys,json,os
from scipy.ndimage import uniform_filter,binary_dilation
from PIL import Image,ImageDraw
m,h=(Path(os.environ[k]) for k in ('M17','M11'));sys.path.insert(0,str(m));from cotejo_dos_fotos import d,cam,keys,rgb,coords,sample,score
data=np.load(d/'emisores-y-receptores-qa.npz');ids=data['front_right'];pos=data['front_right_label'];d0=rgb(d/'control-color.png');d1=rgb(h/'traje/por-foto-color.png');d2=rgb(d/'contradiccion-color.png')
sheet=Image.new('RGB',(5*178,3*145),'#eee');dr=ImageDraw.Draw(sheet);doc={}
for row,(i,tag) in enumerate([(0,'frente: baja naranja real'),(3,'derecha: baja naranja real'),(1,'izq.: baja naranja falso')]):
 if i==1:
  ids=data['left_top'];pos=~data['left_top_label']
 xy=coords(i,ids);ar=[p[:,i*512:(i+1)*512] for p in (d0,d1,d2)];v=[score(sample(im,xy))>0 for im in ar]
 sel=pos&v[0]&~v[2] if i!=1 else pos&~v[0]&v[1]&~v[2]
 ia=np.unique(np.rint(xy[sel]).astype(int),axis=0);mask=np.zeros((512,512),bool);mask[ia[:,0],ia[:,1]]=True
 if not len(ia):continue
 y,x=np.unravel_index(uniform_filter(mask.astype('f'),31).argmax(),mask.shape);box=tuple(map(int,(x-44,y-34,x+44,y+34)))
 delta=np.abs(ar[2]-ar[0]).mean(2)[mask]
 doc[tag]={'observaciones':int(sel.sum()),'pixeles':len(ia),'p95_delta_RGB_frente_control':float(np.percentile(delta,95)),'caja':box}
 for j,(im,n) in enumerate(zip([rgb(cam/(keys[i]+'-ref.png')),*ar,np.where(binary_dilation(mask)[:,:,None],[255,0,180],ar[2])],['foto','control','por camara H11','H17','puntos en H17'])):
  pic=Image.fromarray(np.uint8(im)).crop(box).resize((165,125),Image.Resampling.NEAREST);sheet.paste(pic,(178*j,row*145));dr.text((178*j+3,row*145+126),keys[i]+' / '+n,fill='black')
(m/'positivo-y-negativo.jpg').parent.mkdir(exist_ok=True);sheet.save(m/'positivo-y-negativo.jpg',quality=97);(m/'positivo-y-negativo.json').write_text(json.dumps(doc,indent=2));print(doc)
