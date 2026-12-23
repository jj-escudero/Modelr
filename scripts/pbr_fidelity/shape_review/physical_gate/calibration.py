"""Fit nonnegative lamps only on unchanged registered foreground of this parent."""
import json,subprocess,hashlib
from PIL import Image
import numpy as np
from scipy import ndimage as nd
from scipy.optimize import nnls
from .measure import actual_taps,linear,srgb
from .runtime import executable,render_views

def calibrate(parent,job,dest,case,views,changed,*,sizes=(512,768)):
 rig=dest/'calibracion';rig.mkdir()
 cams=lambda n:rig/('camaras-'+str(n))
 for n in sizes:
  cmd=[executable('NATIVE_REVIEW_CAMERAS'),parent,job/'request.json',cams(n),str(n)]
  with (rig/(str(n)+'.log')).open('wb') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
  meta=json.loads((cams(n)/'registration.json').read_text())
  snap=json.loads((parent/'snapshot.json').read_text())['sha256']
  if (meta['size']!=n or meta['meshSHA256']!=snap['mesh.tmesh'] or meta['albedoSHA256']!=snap['albedo.png']
      or meta['guideSHA256']!=json.loads((job/'run.json').read_text())['guideSHA256']
      or meta['requestSHA256']!=hashlib.sha256((job/'request.json').read_bytes()).hexdigest()):
   raise ValueError('Camera bank is not registered to this material/request')
  if {p.name[:-8] for p in cams(n).glob('*-ref.png')}!=set(views):raise ValueError('Registered guide set differs from request')
 render_views('bases',parent/'checkpoint.glb',job,cams(512),rig/'bases',512,views)
 names=['ambiente','frontal','arriba','izquierda','derecha','inferior','contraluz'];coef={};cam=cams(512)
 for key in views:
  g=np.asarray(Image.open(cam/(key+'-ref.png')).convert('RGB'),dtype='f');uv=np.memmap(cam/(key+'.f32'),'f','r').reshape(512,512,4);base=rig/'bases'/(key+'-entera')
  valid=nd.distance_transform_edt((np.load(base/'alpha.npy')>.99)&(uv[...,3]>0)&(np.asarray(Image.open(cam/(key+'-mask.png')).convert('L'))>232))>3
  ii,w=actual_taps(uv[...,:2].reshape(-1,2),changed.shape);near=nd.maximum_filter(((changed.ravel()[ii]&(w>0)).any(1)).reshape(512,512),9)
  yy,xx=np.indices(valid.shape);train=valid&~near&((yy//17+xx//17)%2==0);y,x=np.where(train);y,x=y[::3],x[::3]
  if len(y)<50:return None,None
  P=np.stack([np.load(base/(name+'.npy'))[y,x] for name in names],axis=-1).astype(float);A=P.reshape(-1,len(names));target=linear(g[y,x]).ravel();w0=np.repeat(linear(g[y,x]).mean(1).clip(.025)**-.6,3);ww=w0.copy()
  for _ in range(4):
   co=nnls(np.vstack([A*ww[:,None],np.eye(len(names))*.07]),np.r_[target*ww,np.zeros(len(names))])[0];err=abs(srgb(P@co)-g[y,x]).mean(1);ww=w0*np.repeat(np.sqrt(np.minimum(1,14/err.clip(1))),3)
  coef[key]=dict(luces=dict(zip(names,co.tolist())),muestras_ajuste=len(y))
 (rig/'luces.json').write_text(json.dumps(coef,indent=2));return rig,cams
