from pathlib import Path
import numpy as np,os,json,hashlib,sys
from PIL import Image
from scipy.ndimage import gaussian_filter as gf,distance_transform_edt as edt
z,o=(Path(os.environ[k]) for k in ('Z','M13'));sys.path.insert(0,str(Path.home()/'Workspace/Modelr-fork/scripts/pbr_fidelity/shape_review'));from physical_gate.measure import scene,srgb
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();files=[];manifest={}
def raw(img,ok,f):
 w=np.array([.2126,.7152,.0722]);y=img@w;c=img-y[:,:,None];lc=gf(c*ok[:,:,None],(6,6,0))/np.maximum(gf(ok.astype('f'),6)[:,:,None],.0001)
 dc=c-lc;dc=dc-dc@w[...,None];room=np.max(abs(dc),axis=2,keepdims=True)
 change=dc*np.minimum(1,.24/np.maximum(room,1e-8));change*=np.clip((edt(ok)-5)/5,0,1)[:,:,None]
 x=(.5+change).astype('<f4');x.tofile(f);return np.abs(change).mean(2)
for k,name,light in [('centauro','centauro-desde-inicio-nativo-01','nativa'),('moto','moto-perfil-checkpoint-01','nativa'),('tortuga','tortuga-desde-inicio-nativo-01','alterna')]:
 j=z/name/'paint';p=j/'parent';r=j/'iterative-decoder-review/round-01/revision-ia-regional';reg=r/'calibracion/camaras-512';md=json.loads((reg/'registration.json').read_text());d=o/k;d.mkdir()
 sn=json.loads((r.parent/'parent/snapshot.json').read_text())['sha256']
 assert sha(p/'checkpoint.glb')==sn['checkpoint.glb'] and sha(p/'albedo.png')==sn['albedo.png']==md['albedoSHA256'];manifest[k]=dict(parent=sn['checkpoint.glb'],light=light,reg=sha(reg/'registration.json'),render={})
 for key in ['left','back','right','top','bottom']:
  ar=scene(r/('padre-'+light),key);manifest[k]['render'][key]=sha(r/('padre-'+light)/(key+'-entera/rgba.npy'));uv=np.fromfile(reg/(key+'.f32'),'<f4').reshape(512,512,4);ok=(uv[:,:,3]>0)&(ar[:,:,3]>.995)
  target=np.asarray(Image.open(reg/(key+'-albedo.png')).convert('RGB')).astype('f')/255
  for n,a in [('foto',srgb(ar[:,:,:3])/255),('objetivo',target)]:
   f=d/(key+'-'+n+'.f32');raw(a,ok,f);files.append(str(f))
  mask=(ok.reshape(64,8,64,8).mean((1,3))>.98);mask.astype('B').tofile(d/(key+'-mask.u8'))
# Real six guide target receives identical H3 inputs; no goal GLB or result file is read to construct these.
h=Path(os.environ['J'])/'traje';d=o/'traje'
for key in 'front left back right top bottom'.split():
 f=d/(key+'-foto.f32');f.symlink_to(h/(key+'.f32'));files.append(str(f))
(o/'lista.txt').write_text('\n'.join(files));(o/'procedencia.json').write_text(json.dumps(manifest,indent=2))
