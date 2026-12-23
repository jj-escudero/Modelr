"""QA of failure mechanism: did a true corroborated positive fall INSIDE an active grey query row?"""
from pathlib import Path
import numpy as np,sys,json,os
m=Path(os.environ['M15']);sys.path.insert(0,str(m));from cotejo_dos_fotos import d,cam,keys,rgb,coords,sample,score
data=np.load(d/'emisores-y-receptores-qa.npz');inds=data['front_right'];pos=data['front_right_label']
pics=[rgb(d/(a+'-color.png')) for a in ('control','acromatico')];doc={}
for i in [0,3]:
 xy=coords(i,inds);v=[score(sample(im[:,512*i:512*(i+1)],xy))>0 for im in pics];bad=pos&v[0]&~v[1];yx=np.unique(np.rint(xy[bad]).astype(int),axis=0);row={}
 for g in [32,64]:
  rr=np.fromfile(d/f'{g}-rows.i32','<i4');w=np.fromfile(d/f'{g}-neutro.u8','B');ii=yx//(512//g);ids=i*g*g+ii[:,0]*g+ii[:,1];tag=np.zeros(6*g*g,'i');tag[rr]=1+w
  row[g]={'total':len(ids),'no_activa':int((tag[ids]==0).sum()),'dos_vistas_color':int((tag[ids]==1).sum()),'dos_vistas_gris':int((tag[ids]==2).sum())}
 doc[keys[i]]=row
(m/'huella-en-la-franja-perdida.json').write_text(json.dumps(doc,indent=2));print(doc)
