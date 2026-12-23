from pathlib import Path
import numpy as np,os,json,struct,hashlib,io
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter as blur,distance_transform_edt as edt,map_coordinates
from sklearn.ensemble import ExtraTreesRegressor
import joblib
z,e,m=(Path(os.environ[k]) for k in ('Z','E','M10'));pr=json.loads((e/'protegidos-antes.json').read_text());d=z.parent
cases={'centauro':('centauro-desde-inicio-nativo-01/paint','centauro-'),'moto':('moto-perfil-checkpoint-01/paint','anclas-'),'tortuga':('tortuga-desde-inicio-nativo-01/paint','tortuga-'),'robot':('robot-revisor-semantico-01/paint','/02 - Robot'),'orco':('orco','/Orco - Paint'),'traje':('traje-seis-desde-shape-factorial-01/g6-s1714655987/paint','banco-neutro-')}
sha=lambda b:hashlib.sha256(b).hexdigest()
def glb(p):
 b=p.read_bytes();n=struct.unpack_from('<I',b,12)[0];j=json.loads(b[20:20+n]);data=b[28+n:]
 def view(i):
  v=j['bufferViews'][i];o=v.get('byteOffset',0);return data[o:o+v['byteLength']]
 pp=j['meshes'][0]['primitives'][0];g={}
 for k,i in pp['attributes'].items()|{'INDEX':pp['indices']}.items():
  q=j['accessors'][i];bv=j['bufferViews'][q['bufferView']];g[k]=[sha(view(q['bufferView'])),q['type'],q['count'],q.get('byteOffset',0),q['componentType'],bv.get('byteStride')]
 mat=j['materials'][pp.get('material',0)]['pbrMetallicRoughness']; t=mat['baseColorTexture']['index'];return g,np.asarray(Image.open(io.BytesIO(view(j['images'][j['textures'][t]['source']]['bufferView']))).convert('RGB')).astype('f')/255,sha(b)
def case(name):
 path,tag=cases[name];j=z/path;reg=j/'iterative-decoder-review/round-01/revision-ia-regional/calibracion/camaras-512';reg={'orco':z/'orco-ia-desde-padre-01/revision-ia-regional/calibracion/camaras-512','traje':z/'traje-seis-desde-shape-factorial-01/camaras-de-soporte','robot':j/'iterative-decoder-review/round-01/decoder-cameras-512'}.get(name,reg)
 bestkey=next(k for k in pr if tag in k);a,tex,h=glb(d/bestkey);b,_,h2=glb(j/'parent/checkpoint.glb');assert h==pr[bestkey] and all(a[k]==b[k] for k in ['POSITION','INDEX','TEXCOORD_0'])
 receipt=json.loads((reg/'registration.json').read_text());req=json.loads((j/'request.json').read_text());assert all(sha(Path(v).read_bytes())==receipt['guideSHA256'][k] for k,v in req['references'].items())
 assert sha((j/'parent/mesh.tmesh').read_bytes())==receipt['meshSHA256']
 data=[]
 for key in ['left','back','right','top','bottom']:
  if key not in req['references']:continue
  ph=np.asarray(Image.open(reg/(key+'-ref.png')).convert('RGB')).astype('f')/255
  uv=np.fromfile(reg/(key+'.f32'),'<f4').reshape(512,512,4);ok=(uv[:,:,3]>0)&(np.array(Image.open(reg/(key+'-mask.png')).convert('L'))>245)
  coord=np.stack([uv[:,:,1]*tex.shape[0]-.5,uv[:,:,0]*tex.shape[1]-.5]);al=np.stack([map_coordinates(tex[:,:,i],coord,order=1,mode='nearest') for i in range(3)],2)
  safe=edt(ok)>8
  if not safe.any():continue
  w=np.array([.2126,.7152,.0722],dtype='f')
  def avg(x,s):
   return blur(x*ok[:,:,None],(s,s,0))/np.maximum(blur(ok.astype('f'),s)[:,:,None],1e-5)
  def get(x):
   y=(x@w)[:,:,None];c=x-y;return c-avg(c,6)
  x=get(ph);y=get(al)
  # Features measure the photo at several scales, not its colour identity, screen position, or protected material.
  lum=(ph@w)[:,:,None];chr=ph-lum;f=[lum,np.linalg.norm(chr,axis=2,keepdims=True)]
  for s in [1.5,4,9]:
   diff=ph-avg(ph,s);dl=(diff@w)[:,:,None];dc=diff-dl
   energy=np.linalg.norm(dc,axis=2,keepdims=True);f.extend([abs(dl),energy,energy/(abs(dl)+.02),avg(energy,s)])
  take=safe&(np.linalg.norm(x,axis=2)>.012);f=np.concatenate(f,axis=2).astype('f')
  data.append((key,f[take],x[take],y[take]))
  if name in ['robot','orco','traje'] and (name,key) in [('robot','back'),('orco','left'),('traje','right')]:
   # This display is held-model evaluation only, never persisted to Paint.
   pred=np.zeros_like(x);pred[take]=np.clip(model.predict(f[take]),0,2)[:,None]*x[take];box={'robot':(58,118,452,300),'orco':(193,104,319,351),'traje':(193,58,336,360)}[name]
   im=Image.new('RGB',(5*224,214),'#eee');dr=ImageDraw.Draw(im)
   for ii,(pix,n) in enumerate([(ph,'foto'),(al,'mejor GLB sin luz'),(.5+x,'detalle fuente'),(.5+pred,'indicio aprendido'),(.5+y,'detalle aprobado')]):
    tile=Image.fromarray(np.uint8(np.clip(pix,0,1)*255)).crop(box);tile.thumbnail((221,179));im.paste(tile,(ii*224+(224-tile.width)//2,0));dr.text((ii*224+4,183),name+' / '+n,fill='black')
   im.save(m/(name+'-diagnostico.jpg'),quality=96)
 return data,{'best':str(d/bestkey),'bestSha':h,'parentSha':h2,'registrationSha':sha((reg/'registration.json').read_bytes())}
def flatten(rows):return tuple(np.concatenate([r[i] for r in rows]) for i in [1,2,3])
def norm(x):return np.linalg.norm(x,axis=1)
train=['centauro','moto','tortuga'];meta={};fx=[];xx=[];yy=[];ww=[];rng=np.random.default_rng(273)
for k in train:
 rows,meta[k]=case(k);f,x,y=flatten(rows);idx=rng.choice(len(f),min(len(f),45000),replace=False);fx.append(f[idx]);xx.append(x[idx]);yy.append(y[idx]);ww.append(np.full(len(idx),1/len(idx)))
f,x,y,w=map(np.concatenate,[fx,xx,yy,ww]);mass=(x*x).sum(1);ratio=(x*y).sum(1)/mass;gain=float(np.clip((w*mass*ratio).sum()/(w*mass).sum(),0,2))
model=ExtraTreesRegressor(n_estimators=36,max_depth=7,min_samples_leaf=60,random_state=273,n_jobs=2)
model.fit(f,ratio,sample_weight=w*mass);joblib.dump(model,m/'ajuste.joblib')
def assess(f,x,y):
 z=np.clip(model.predict(f),0,2)[:,None]*x
 obs=(norm(y)>=.025)&((x*y).sum(1)>.6*norm(x)*norm(y))
 flat=(norm(y)<.007)&(norm(x)>.025)
 d={}
 for n,est in [('nulo',np.zeros_like(x)),('foto',x),('ganancia-fija',x*gain),('aprendido',z)]:
  d[n]=dict(rmse=float(np.sqrt(((y-est)**2).sum(1).mean())),sensibilidad=float(np.mean(norm(est)[obs]>.018)) if obs.any() else None,emision_en_aprobado_plano=float(np.mean(norm(est)[flat]>.018)) if flat.any() else None)
 return dict(n=len(f),confirmados=int(obs.sum()),planos=int(flat.sum()),metodos=d)
res={};passes={}
for k in ['robot','orco','traje']:
 rows,meta[k]=case(k);r=res[k]={a:assess(b,c,d) for a,b,c,d in rows};r['total']=assess(*flatten(rows));d0=r['total']['metodos'];a=d0['aprendido'];passes[k]=a['rmse']<min(d0[n]['rmse'] for n in ('nulo','foto','ganancia-fija')) and a['sensibilidad']>=d0['foto']['sensibilidad']-.05
(m/'resultado.json').write_text(json.dumps(dict(gain=gain,meta=meta,results=res,pass_mesh=passes),indent=2));print('gain',gain,passes);print({k:v['total'] for k,v in res.items()})
