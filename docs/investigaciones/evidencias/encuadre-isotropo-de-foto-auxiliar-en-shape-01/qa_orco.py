from pathlib import Path
import numpy as np,json,hashlib,struct,io,os
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,distance_transform_edt as edt
z=Path(os.environ['Z']);o=Path(os.environ['M21']);d=o/'orco';j=z/'orco';cam=z/'orco-ia-desde-padre-01/revision-ia-regional/calibracion/camaras-512';best=Path.home()/'Desktop/Orco - Paint con 6 referencias.glb'
def glb(p):
 b=p.read_bytes();n=struct.unpack_from('<I',b,12)[0];g=json.loads(b[20:20+n]);data=b[28+n:]
 def view(i):
  v=g['bufferViews'][i];st=v.get('byteOffset',0);return data[st:st+v['byteLength']]
 pp=g['meshes'][0]['primitives'][0];geom={}
 for k,i in pp['attributes'].items()|{'INDEX':pp['indices']}.items():
  a=g['accessors'][i];geom[k]=[hashlib.sha256(view(a['bufferView'])).hexdigest(),a['type'],a['count'],a.get('byteOffset',0),a['componentType']]
 m=g['materials'][0]['pbrMetallicRoughness']; t=m['baseColorTexture']['index']
 return geom,np.asarray(Image.open(io.BytesIO(view(g['images'][g['textures'][t]['source']]['bufferView']))).convert('RGB')).astype('f')
g,t=glb(best);pg,_=glb(j/'parent/checkpoint.glb');assert all(g[k]==pg[k] for k in ('POSITION','INDEX','TEXCOORD_0'))
keys='front left back right top bottom'.split();rgb=lambda f:np.asarray(Image.open(f).convert('RGB')).astype('f')
chrom=lambda a:(a+3)/(a+3).sum(2,keepdims=True)
s=Image.new('RGB',(4*237,6*156),'#eee');dr=ImageDraw.Draw(s)
locations=[('front',(220,51,290,130),'cara'),('left',(208,48,302,135),'colmillo'),('left',(201,182,302,248),'cinturon'),('front',(201,182,305,245),'hebilla'),('back',(170,265,341,443),'piernas'),('right',(196,180,302,251),'cinturon perfil der.')];doc={}
for i,v in enumerate(keys[:4]):
 uv=np.fromfile(cam/(v+'.f32'),'<f4').reshape(512,512,4);ok=uv[:,:,3]>0;fg=np.array(Image.open(cam/(v+'-mask.png')).convert('L'))>245
 ref=rgb(cam/(v+'-ref.png'));ref[~fg]=255
 p=np.stack([uv[:,:,1]*t.shape[0]-.5,uv[:,:,0]*t.shape[1]-.5]);material=np.stack([map_coordinates(t[:,:,ii],p,order=1,mode='nearest') for ii in range(3)],2);material[~ok]=255
 col=[ref,material]+[rgb(d/(arm+'-color.png'))[:,512*i:512*(i+1)] for arm in ['control','espacial']]
 mr=[rgb(d/(arm+'-mr.png'))[:,512*i:512*(i+1)] for arm in ['control','espacial']]
 safe=edt(ok&fg)>5;areas={'interior':safe}
 for kk,box,name in locations:
  if v!=kk:continue
  x,y,xx,yy=box;mask=np.zeros_like(safe);mask[y:yy,x:xx]=True;areas[name]=safe&mask
 err=[np.linalg.norm(chrom(x)-chrom(ref),axis=2) for x in col[1:]]
 delta=err[1]-err[2];out={}
 for name,m in areas.items():
  if not np.any(m):continue
  out[name]={'pixels':int(m.sum()),'errCromaMejorControlTratada':[round(float(np.mean(e[m])),6) for e in err],'favorables_sup_003':int(((delta>.03)&m).sum()),'adversos_sup_003':int(((delta<-.03)&m).sum()),'rgbDelta95':float(np.percentile(abs(col[3]-col[2]).mean(2)[m],95)),'mrDelta95':float(np.percentile(abs(mr[1]-mr[0])[:,:,1:].mean(2)[m],95))}
 doc[v]=out
 for row,(k,box,name) in enumerate(locations):
  if k!=v:continue
  for c,a in enumerate(col):
   im=Image.fromarray(np.uint8(a)).crop(box);im.thumbnail((225,120));scale=min(225/im.width,120/im.height);im=im.resize((int(im.width*scale),int(im.height*scale)),Image.Resampling.BICUBIC)
   s.paste(im,(237*c+(237-im.width)//2,156*row));dr.text((237*c+2,156*row+124),name+' | '+['foto','aprobado s/luz','control','H21'][c],fill='black')
s.save(d/'detalles-orco.jpg',quality=97);(d/'medidas.json').write_text(json.dumps(doc,indent=2));print(json.dumps(doc))
