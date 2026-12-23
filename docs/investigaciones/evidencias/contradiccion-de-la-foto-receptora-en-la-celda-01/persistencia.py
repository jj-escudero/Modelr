from pathlib import Path
import numpy as np,sys,json,os
from scipy.ndimage import distance_transform_edt as edt
from PIL import Image,ImageDraw
m,h=(Path(os.environ[k]) for k in ('M17','M11'));sys.path.insert(0,str(m));from cotejo_dos_fotos import d,cam,keys,rgb,coords,sample,score
control=rgb(d/'control-color.png');base=rgb(h/'traje/por-foto-color.png');alt=rgb(d/'contradiccion-color.png');data=np.load(d/'emisores-y-receptores-qa.npz');doc={}
for a,b in [(1,2),(1,4),(2,3)]:
 name=keys[a]+'_'+keys[b];inds=data[name];pos=data[name+'_label'];row={}
 for i in [a,b]:
  xy=coords(i,inds);states=[score(sample(im[:,512*i:512*(i+1)],xy))>0 for im in [control,base,alt]];safe=(~pos)&~states[0]
  def count(mask):return [int(mask.sum()),len(np.unique(np.rint(xy[mask]).astype(int),axis=0))]
  row[keys[i]]={'H11_falsos':count(safe&states[1]),'H17_corrige_de_esos':count(safe&states[1]&~states[2]),'H17_introduce_distintos':count(safe&~states[1]&states[2])}
 doc[name]=row
for k in ['back','top','bottom','right']:
 i=keys.index(k);sl=np.s_[:,i*512:(i+1)*512,:];uv=np.fromfile(cam/(k+'.f32'),'<f4').reshape(512,512,4);fg=np.asarray(Image.open(cam/(k+'-mask.png')).convert('L'))>245;safe=edt((uv[:,:,3]>0)&fg)>4
 V=lambda a:score(a.reshape(-1,3)).reshape(512,512)>0;lab=V(rgb(cam/(k+'-ref.png')));ok=[V(im[sl])==lab for im in [control,base,alt]];g=safe&~ok[0]&ok[1];r=safe&ok[0]&~ok[1]
 doc[k]={'ganados_H11':int(g.sum()),'conservados_H17':int((g&ok[2]).sum()),'regresiones_H11':int(r.sum()),'reparadas_H17':int((r&ok[2]).sum())}
(d/'persistencia-real.json').write_text(json.dumps(doc,indent=2));print(doc)
