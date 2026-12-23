from pathlib import Path
import numpy as np,json,os
from PIL import Image,ImageDraw
m=Path(os.environ['M21'])
ch=lambda a:(a+3)/(a+3).sum(2,keepdims=True)
import sys
for k in sys.argv[1:] or ('orco','robot','traje'):
 d=m/k;md=json.loads((d/'procedencia.json').read_text());reg=Path(md['reg']);imgs={v:[np.asarray(Image.open(reg/(v+'-ref.png')).convert('RGB')).astype('f')]+[np.fromfile(d/(v+'-'+tag+'.f32'),'<f4').reshape(512,512,3)*255 for tag in ('original','situada')] for v in md['refs']};doc={}
 for name,row in np.load(d/'bordes-qa.npz').items():
  a,b=name.split('_');f,t,s,h,pos=row.T;active=[];false=[]
  for v,i,j in [(a,f,t),(b,s,h)]:
   ds=[ch(im).reshape(-1,3)[j]-ch(im).reshape(-1,3)[i] for im in imgs[v]];amp=np.linalg.norm(ds[0],axis=1)
   active.append(np.stack([(x*ds[0]).sum(1)>.5*amp**2 for x in ds[1:]]));false.append(np.stack([np.linalg.norm(x,axis=1)>.045 for x in ds[1:]]))
  doc[name]=dict(n=[int(pos.sum()),int((1-pos).sum())],positivos_en_ambas=(active[0]&active[1])[:,pos==1].sum(1).tolist(),falsos_en_alguna=(false[0]|false[1])[:,pos==0].sum(1).tolist())
 (d/'extremos-entrada.json').write_text(json.dumps(doc,indent=2));print(k,{key:np.sum([r[key] for r in doc.values()],axis=0).tolist() for key in ['n','positivos_en_ambas','falsos_en_alguna']})
