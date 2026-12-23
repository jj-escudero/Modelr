from pathlib import Path
import numpy as np,json,sys,os
from PIL import Image,ImageDraw
m=Path(os.environ['M25']);o=Path(os.environ['M26']);sys.path.insert(0,str(m));from mapa import lines,sample,ch
doc={}
for k in ('orco','robot','traje'):
 d=m/k;en=np.load(m/(k+'-inscripcion-qa.npz'));md=json.loads((Path(os.environ['M18'])/k/'procedencia.json').read_text());reg=Path(md['reg']);imgs={};unscaled={};maps={};keys=['raw','alpha_only','resize_only','resize_and_alpha','native_png']
 for name,v,f,*_ in lines:
  if name!=k:continue
  im=np.array(Image.open(f).convert('RGBA'));w,h=im.shape[1],im.shape[0];xy=np.fromfile(d/(v+'-coords-qa.f32'),'f').reshape(512,512,2);full=(xy+.5)*np.array([h/512,w/512])-.5;maps[v]=full;rgb=im[:,:,:3].astype('f');a=im[:,:,3:4].astype('f')/255
  def resize(arr):return np.stack([np.asarray(Image.fromarray(arr[:,:,i].astype('f')).resize((512,512),Image.Resampling.BICUBIC)) for i in range(arr.shape[2])],2)
  small=resize(rgb);sa=resize(a).clip(0,1);actual=np.asarray(Image.open(d/(v+'-sensor.png')).convert('RGB')).astype('f')
  ref=np.asarray(Image.open(reg/(v+'-ref.png')).convert('RGB')).astype('f').reshape(-1,3)
  imgs[v]=[ch(ref)]+[ch(sample(ar,pos)) for ar,pos in [(rgb,full),(a*rgb+(1-a)*255,full),(small.clip(0,255),xy),((sa*small+(1-sa)*255).clip(0,255),xy),(actual,xy)]]
  unscaled[v]=im
 reports={};reasons={}
 for cls in ['perdidas','conservadas','ausencia']:
  rows=[];cause=[]
  for key in en.files:
   va,vb,c=key.split('_')
   if c!=cls:continue
   f,t,s,z=en[key].T;ok=[]
   for v,l,r in [(va,f,t),(vb,s,z)]:
    ds=[u[r]-u[l] for u in imgs[v]];gt=ds[0];amp=np.linalg.norm(gt,axis=1);ok.append(np.stack([np.linalg.norm(q,axis=1)>.045 if c=='ausencia' else np.sum(q*gt,axis=1)>.5*amp**2 for q in ds[1:]],axis=1))
   res=ok[0]|ok[1] if c=='ausencia' else ok[0]&ok[1];rows.extend(res)
   if c=='perdidas':
    bad=res[:,0]&~res[:,4]
    for ii in np.flatnonzero(bad):cause.append([key,[int(a[ii]) for a in (f,t,s,z)],res[ii].astype(int).tolist()])
  ar=np.asarray(rows);reports[cls]={n:int(x) for n,x in zip(keys,ar.sum(0))};reasons[cls]=cause
 doc[k]=dict(totales=reports,casos=reasons['perdidas']);print(k,reports)
(o/'factorial.json').write_text(json.dumps(doc,indent=2))
