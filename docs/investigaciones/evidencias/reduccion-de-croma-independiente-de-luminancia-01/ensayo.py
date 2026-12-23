from pathlib import Path
import numpy as np,json,sys,os
from PIL import Image
from scipy.ndimage import distance_transform_edt
m,h,base,o=map(Path,[os.environ['M25'],os.environ['M18'],os.environ['M21'],os.environ['M27']]);sys.path.insert(0,str(m));from mapa import lines,sample,ch
lum=np.array([.2126,.7152,.0722]);doc={}
def resize(im):return np.stack([np.asarray(Image.fromarray(c.astype('f')).resize((512,512),Image.Resampling.BICUBIC)) for c in im.transpose(2,0,1)],2)
for k in ('orco','robot','traje'):
 d=o/k;d.mkdir(exist_ok=True);en=np.load(m/(k+'-inscripcion-qa.npz'));md=json.loads((h/k/'procedencia.json').read_text());reg=Path(md['reg']);imgs={};met={}
 for name,v,f,*_ in lines:
  if name!=k:continue
  ph=np.array(Image.open(f).convert('RGBA')).astype('f');xy=np.fromfile(m/k/(v+'-coords-qa.f32'),'f').reshape(512,512,2);native=np.fromfile(base/k/(v+'-original.f32'),'f').reshape(512,512,3)*255;src=ph[:,:,:3];a=resize(ph[:,:,3:4])[:,:,0]
  # Paired counterfactual, identical area filter and same real illumination. Do not mix with white/background.
  simple=np.clip(resize(src),0,255);dch=resize(ch(src))-ch(simple);fixed=np.maximum(ch(native)+dch,0);Y=(native+3)@lum;tgt=(fixed*(Y/np.maximum(fixed@lum,1e-8))[:,:,None])-3;diff=tgt-native
  wt=np.minimum(1,np.min(np.where(diff>1e-7,(255-native)/np.maximum(diff,1e-7),np.where(diff< -1e-7,-native/np.minimum(diff,-1e-7),1)),axis=2))
  safe=distance_transform_edt(a>245)>2;wt*=safe if v!='front' else 0
  cand=np.clip(native+wt[:,:,None]*diff,0,255);assert np.max(abs((cand-native)@lum))<1e-4; (cand.astype('f')/255).tofile(d/(v+'-fuente.f32'))
  ref=np.array(Image.open(reg/(v+'-ref.png')).convert('RGB')).astype('f');imgs[v]=[ch(ref.reshape(-1,3)),ch(sample(native,xy)),ch(sample(cand,xy))]
 for cls in ('perdidas','conservadas','ausencia'):
  res=np.zeros(5,'i')
  for key in en.files:
   a,b,c=key.split('_')
   if c!=cls:continue
   f,t,s,z=en[key].T;ok=[]
   for n,l,r in [(a,f,t),(b,s,z)]:
    ds=[ar[r]-ar[l] for ar in imgs[n]];gt=ds[0];amp=np.linalg.norm(gt,axis=1);ok.append(np.stack([np.linalg.norm(q,axis=1)>.045 if c=='ausencia' else (gt*q).sum(1)>.5*amp**2 for q in ds[1:]]))
   old,new=ok[0]|ok[1] if c=='ausencia' else ok[0]&ok[1];res+=np.array([len(f),old.sum(),new.sum(),(~old&new).sum(),(old&~new).sum()])
  met[cls]=res.tolist()
 doc[k]=met
(o/'medidas.json').write_text(json.dumps(doc,indent=2));print(doc)
