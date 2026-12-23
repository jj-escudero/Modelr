from pathlib import Path
import numpy as np,json,hashlib,os
from PIL import Image
from scipy.ndimage import map_coordinates
o,h,ph=(Path(os.environ[k]) for k in ('M25','M18','PH'));ctx={};exec((Path(os.environ['M10'])/'estudio.py').read_text().split('def case(name)')[0],ctx);pr,d0,glb=ctx['pr'],ctx['d'],ctx['glb'];keys='front left back right top bottom'.split()
ch=lambda a:(a+3)/(a+3).sum(2,keepdims=True)
for k in ('orco','robot','traje'):
 md=json.loads((h/k/'procedencia.json').read_text());j=Path(md['j']);reg=Path(md['reg']);best=next(n for n in pr if ctx['cases'][k][1] in n);files=[d0/best,j/'parent/checkpoint.glb',j/'result/result.glb'];stage=['aprobado','nativo_hoja','nativo_bake0','nativo_padre','nativo_resultado'];textures=[];checks={}
 for f in files:
  g,t,hh=glb(f);textures.append(t*255);checks[str(f)]=hh
  if len(textures)==1:geo=g;assert hh==pr[best]
  else:assert all(geo[q]==g[q] for q in ['POSITION','INDEX','TEXCOORD_0'])
 bare=np.array(Image.open(j/'bake0.png').convert('RGB')).astype('f');native=np.array(Image.open(j/'decoder-color.png').convert('RGB')).astype('f');views={}
 for v in md['refs']:
  i=keys.index(v);uv=np.fromfile(reg/(v+'.f32'),'<f4').reshape(-1,4);photo=np.asarray(Image.open(reg/(v+'-ref.png')).convert('RGB')).astype('f')
  def sample(tex):
   coords=np.stack([uv[:,1]*tex.shape[0]-.5,uv[:,0]*tex.shape[1]-.5]);return np.stack([map_coordinates(c,coords,order=1,mode='nearest') for c in tex.transpose(2,0,1)],1).reshape(512,512,3)
  views[v]=[ch(a).reshape(-1,3) for a in [photo,sample(textures[0]),native[:,512*i:512*(i+1)],sample(bare),sample(textures[1]),sample(textures[2])]]
 enrolled={};rows={}
 for pair,R in np.load(ph/k/'bordes-qa.npz').items():
  a,b=pair.split('_');f,t,s,z,label=R.T;hits=[];bad=[]
  for v,l,r in [(a,f,t),(b,s,z)]:
   ds=[im[r]-im[l] for im in views[v]];gt=ds[0];amp=np.linalg.norm(gt,axis=1);hits.append(np.stack([(gt*v).sum(1)>.5*amp**2 for v in ds[1:]]));bad.append(np.stack([np.linalg.norm(v,axis=1)>.045 for v in ds[1:]]))
  # Both NATIVE view sheets inspected separately; don't silently turn two view measurements into one physical defect.
  count=hits[0][1].astype(int)+hits[1][1].astype(int);fin=hits[0][-1]&hits[1][-1];ap=hits[0][0]&hits[1][0];pos=label==1;d={}
  # These enrolled indices and class tags are evaluation only. Never hand them to the source encoder.
  select=(label==1)&(count==0)&~fin&~ap;kept=(label==1)&(count==2)&fin&ap;negative=(label==0)
  for n,sel in [('perdidas',select),('conservadas',kept),('ausencia',negative)]:enrolled[pair+'_'+n]=R[sel,:4].copy()
  for n in (0,1,2):
   g=pos&(count==n);d[str(n)]={'total':int(g.sum()),'falla_tras_bake_y_post':int((g&~fin).sum()),'fallan_tambien_en_aprobado':int((g&~fin&~ap).sum()),'aprobado_acierta':int((g&~fin&ap).sum()),'acertadas_en_resultado':int((g&fin).sum())}
  rows[pair]=d
 np.savez_compressed(o/(k+'-inscripcion-qa.npz'),**enrolled)
 totals={str(i):{q:sum(d[str(i)][q] for d in rows.values()) for q in next(iter(rows.values()))[str(i)]} for i in (0,1,2)}
 (o/(k+'-etapa.json')).write_text(json.dumps({'orden':'numero de camaras nativas que ya tenian el detalle antes de UV','pares':rows,'total':totals},indent=2));print(k,totals)
