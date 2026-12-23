"""One attribution test on archived render pairs, not another fit and not a Paint result."""
from pathlib import Path
import numpy as np,os,json,hashlib,sys
from scipy.ndimage import gaussian_filter as gf,distance_transform_edt as edt
from PIL import Image
z,m=(Path(os.environ[k]) for k in ('Z','M10'));out=m/'diagnostico-del-profesor'
sys.path.insert(0,str(Path.home()/'Workspace/Modelr-fork/scripts/pbr_fidelity/shape_review'));from physical_gate.measure import scene,srgb
w=np.array([.2126,.7152,.0722],dtype='f');res={};sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for k,name in [('centauro','centauro-desde-inicio-nativo-01'),('moto','moto-perfil-checkpoint-01'),('tortuga','tortuga-desde-inicio-nativo-01')]:
 j=z/name/'paint';r=j/'iterative-decoder-review/round-01/revision-ia-regional';reg=r/'calibracion/camaras-512';p=j/'parent'
 assert sha(p/'checkpoint.glb')==sha(r.parent/'parent/checkpoint.glb')
 rec=json.loads((r/'decision.json').read_text());assert rec.get('padre',sha(r.parent/'parent/checkpoint.glb'))==sha(p/'checkpoint.glb')
 assert sha(p/'albedo.png')==json.loads((reg/'registration.json').read_text())['albedoSHA256']
 rows=[]
 for key in ['left','back','right','top','bottom']:
  uv=np.fromfile(reg/(key+'.f32'),'<f4').reshape(512,512,4);ok=uv[:,:,3]>0
  rg=lambda name:np.array(Image.open(reg/(key+'-'+name+'.png')).convert('RGB')).astype('f')/255
  render=[scene(r/('padre-'+l),key) for l in ['nativa','alterna']]
  mask=ok&(np.array(Image.open(reg/(key+'-mask.png')).convert('L'))>245)&(render[0][:,:,3]>.995)&(render[1][:,:,3]>.995)
  def detail(rgb):
   c=rgb-(rgb@w)[:,:,None];return c-gf(c*mask[:,:,None],(6,6,0))/np.maximum(gf(mask.astype('f'),6)[:,:,None],1e-5)
  target=detail(rg('albedo'));sel=(edt(mask)>8)&(np.linalg.norm(target,axis=2)>.025)
  rows.append([detail(a)[sel] for a in [rg('ref')]+[srgb(arr[:,:,:3])/255 for arr in render]]+[target[sel]])
 u=np.concatenate([np.stack(row,axis=0) for row in rows],axis=1);y=u[-1];rec={}
 for title,x in zip(['foto','render-nativo','render-alterno'],u[:3]):
  xx=np.linalg.norm(x,axis=1);yy=np.linalg.norm(y,axis=1);dot=(x*y).sum(1);cos=dot/(xx*yy+1e-8)
  rec[title]=dict(n=len(y),coincidir_direccion_y_amplitud=float(np.mean((cos>.65)&(xx>=.5*yy))),cosMed=float(np.median(cos)),error=float(np.linalg.norm(x-y,axis=1).mean()))
 res[k]=rec
(out/'resultado.json').write_text(json.dumps(res,indent=2));print(res)
