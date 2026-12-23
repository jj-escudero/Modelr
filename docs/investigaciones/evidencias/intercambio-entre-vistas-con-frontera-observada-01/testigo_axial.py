"""QA, never read by Paint. Distinct axial photo on same physical surface, not a held-out input to native diffusion."""
from pathlib import Path
import numpy as np,sys,json,os
from PIL import Image
from scipy.ndimage import distance_transform_edt as edt
from scipy.spatial import cKDTree
z,m,t=(Path(os.environ[k]) for k in ('Z','M8','T'));cam=z/'robot-revisor-semantico-01/paint/iterative-decoder-review/round-01/decoder-cameras-512'
sys.path.insert(0,str(Path.home()/'Workspace/Modelr-estudios/fidelidad/casos/robot-control'));from hombros import materials
keys='front left back right top bottom'.split()
def load(k):
 xyz=np.fromfile(t/'robot'/(k+'-p.f32'),'<f4').reshape(-1,3)
 uv=np.fromfile(cam/(k+'.f32'),'<f4').reshape(-1,4)
 ref=np.array(Image.open(cam/(k+'-ref.png')).convert('RGB')).astype('f')
 a=np.array(Image.open(cam/(k+'-mask.png')).convert('L'))>245
 lab=materials(ref);safe=(uv[:,-1].reshape(512,512)>0)&a
 pure=np.zeros_like(lab)
 for c in range(1,5):pure[edt(safe&(lab==c))>2]=c
 jj=np.flatnonzero(pure.ravel()>0);return jj,xyz[jj],uv[jj,:2],pure.ravel()[jj]
def freeze():
 d={};meta={};views={k:load(k) for k in keys}
 for k in keys[:4]:
  for v in keys[4:]:
   i,p,u,c=views[k];j,q,w,e=views[v];dk,r=cKDTree(q).query(p);dv,l=cKDTree(p).query(q)
   mask=(dk<2.5/512)&(l[r]==np.arange(len(i)))&(np.linalg.norm(u-w[r],axis=1)<5/2048)&(c==e[r]);name=k+'_'+v
   d[name]=np.stack([i[mask],j[r[mask]],c[mask]]);meta[name]=np.bincount(c[mask],minlength=5).tolist()
 np.savez(m/'robot/parejas-axiales.npz',**d);(m/'robot/inscripcion-axial.json').write_text(json.dumps(meta,indent=2));print(meta)
def assess():
 data=np.load(m/'robot/parejas-axiales.npz');doc={}
 for name in data.files:
  i,j,c=data[name];k,v=name.split('_');res={}
  for st in ['mejor','control','cruce']:
   get=lambda k: materials(np.array(Image.open(m/'qa'/st/(k+'-albedo.png')).convert('RGB')).astype('f')).ravel()
   v0=get(k)[i];v1=get(v)[j];res[st]=(v0==c).astype(int)+(v1==c).astype(int)
  doc[name]={}
  for label,idx in [('todos',np.ones_like(c,dtype=bool)),('verde',c==1),('marfil',c==2),('ocre',c==3),('rojo',c==4)]:
   if not idx.any():continue
   old,new=res['control'][idx],res['cruce'][idx]
   doc[name][label]={'pares':int(idx.sum()),'ambas_correctas':[int((val[idx]==2).sum()) for val in res.values()],'mejora':int((new>old).sum()),'retroceso':int((new<old).sum())}
 (m/'qa/axiales-independientes-del-filtro.json').write_text(json.dumps(doc,indent=2));print({k:v.get('todos',{}) for k,v in doc.items()})
(freeze if sys.argv[1]=='inscribir' else assess)()
