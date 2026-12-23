from pathlib import Path
import numpy as np, json,io,os,sys,struct,hashlib
from PIL import Image,ImageDraw
Z,H=map(lambda k:Path(os.environ[k]),('Z','M8'))
sys.path.insert(0,str(Z.parent));from auditar_hitos_robot_en_material_nativo import emblema,hombros
job=Z/'robot-revisor-semantico-01/paint'
cam=job/'iterative-decoder-review/round-01/decoder-cameras-512'
control=H/'robot/control'; alt=H/'robot/cruce'
for d in [control,alt]:
 d.mkdir()
 im=Image.open(d.parent/(d.name+'-color.png'));assert im.size==(3072,512)
 for i,k in enumerate('front left back right top bottom'.split()):im.crop((i*512,0,(i+1)*512,512)).save(d/(k+'-albedo.png'))
def glb(p):
 b=p.read_bytes();n=struct.unpack_from('<I',b,12)[0];j=json.loads(b[20:20+n]);data=b[28+n:]
 def view(i):
  v=j['bufferViews'][i];o=v.get('byteOffset',0);return data[o:o+v['byteLength']]
 pp=j['meshes'][0]['primitives'][0];g={}
 for k,i in pp['attributes'].items()|{'INDEX':pp['indices']}.items():
  q=j['accessors'][i]; g[k]=[hashlib.sha256(view(q['bufferView'])).hexdigest(),q['type'],q['count'],q.get('byteOffset',0),q['componentType']]
 m=j['materials'][0]['pbrMetallicRoughness']; t=m['baseColorTexture']['index']
 return g,np.asarray(Image.open(io.BytesIO(view(j['images'][j['textures'][t]['source']]['bufferView']))).convert('RGB')).astype('f')
gb=Path.home()/'Desktop/PBR - modelos experimentales/Robot/02 - Robot - relieve de las suelas.glb';g,tex=glb(gb);p,_=glb(job/'parent/checkpoint.glb');assert all(g[k]==p[k] for k in ('POSITION','INDEX','TEXCOORD_0'))
out=H/'qa';out.mkdir();doc={'glbSHA':hashlib.sha256(gb.read_bytes()).hexdigest(),'buffers_mejor':g,'buffers_padre':p,'comparacion':'albedo sin iluminar; no confundir con relieve del mejor GLB','stages':{}}
sheet=Image.new('RGB',(4*290,3*175),'#eee');dr=ImageDraw.Draw(sheet)
keys=['front','left','back','right','top','bottom']
for col,k in enumerate(['foto','mejor','control','cruce']):
 path=out/k;path.mkdir()
 for key in keys:
  for n in [key+'-ref.png',key+'-mask.png',key+'.f32']:(path/n).symlink_to(cam/n)
  uv=np.fromfile(cam/(key+'.f32'),'f').reshape(512,512,4);ok=uv[:,:,3]>0;f=path/(key+'-albedo.png')
  if k=='mejor':
   from scipy.ndimage import map_coordinates
   hw=np.stack([uv[:,:,1]*tex.shape[0]-.5,uv[:,:,0]*tex.shape[1]-.5]);ar=np.stack([map_coordinates(tex[:,:,i],hw,order=1,mode='nearest') for i in range(3)],axis=2);Image.fromarray(np.where(ok[:,:,None],ar,255).round().astype('B')).save(f)
  else:f.symlink_to(cam/(key+'-ref.png') if k=='foto' else (control if k=='control' else alt)/(key+'-albedo.png'))
  if key in ['front','back','bottom']:
   y,x=np.where(ok);j=['front','back','bottom'].index(key)
   box=(x.min(),int(y.min()+.13*np.ptp(y)),x.max(),int(y.min()+.55*np.ptp(y))) if key!='bottom' else (100,163,418,351)
   crop=Image.open(f).convert('RGB').crop(box);crop.thumbnail((285,147));sheet.paste(crop,(col*290+(290-crop.width)//2,j*175));dr.text((col*290+3,j*175+151),k+' / '+key,fill='black')
 if k=='foto':continue
 emblema.D=hombros.D=path;emblema.badge(path);hombros.assess(job/'parent',path)
 b=json.loads((path/'emblema.json').read_text());s=json.loads((path/'hombros.json').read_text())
 doc['stages'][k]={'emblema':b,'hombros':{key:{c:round(v['clases_resultado'][['','verde','marfil','ocre','rojo'].index(c)]/v['n'],4) for c,v in s[key]['hombros'].items()} for key in ('front','back')}}
sheet.save(out/'comparativa.png');(out/'resultado.json').write_text(json.dumps(doc,indent=2))
