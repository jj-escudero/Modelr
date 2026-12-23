from pathlib import Path
import numpy as np,json,hashlib,struct,io,os
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,distance_transform_edt as edt
z=Path(os.environ['Z']);o=Path(os.environ['M17']);d=o/'traje';base=z/'traje-seis-desde-shape-factorial-01';j=base/'g6-s1714655987/paint';cam=base/'camaras-de-soporte';best=z.parent/'banco-neutro-y-valor-01/traje-6/experimental.glb'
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
keys=['front','left','back','right','top','bottom']
rgb=lambda f:np.asarray(Image.open(f).convert('RGB')).astype('f')
res={};tiles={}
for i,k in enumerate(keys):
 uv=np.fromfile(cam/(k+'.f32'),'<f4').reshape(512,512,4);ok=uv[:,:,3]>0
 fg=np.array(Image.open(cam/(k+'-mask.png')).convert('L'))>245
 ref=rgb(cam/(k+'-ref.png'));ref[~fg]=255
 p=np.stack([uv[:,:,1]*t.shape[0]-.5,uv[:,:,0]*t.shape[1]-.5])
 material=np.stack([map_coordinates(t[:,:,ii],p,order=1,mode='nearest') for ii in range(3)],2);material[~ok]=255
 col=[ref,material]+[rgb(d/(arm+'-color.png'))[:,512*i:512*(i+1)] for arm in ['control','contradiccion']]
 mr=[rgb(d/(arm+'-mr.png'))[:,512*i:512*(i+1)] for arm in ['control','contradiccion']]
 tiles[k]=[Image.fromarray(u.astype('B')) for u in col]
 def orange(u):
  r,g,b=u.transpose(2,0,1);return (r-g>27)&(g-b>8)&(r>1.5*np.maximum(b,1))
 safe=edt(ok&fg)>4
 # Front is never injected. Background, silhouettes and registration-uncertain borders not used for broad pooled votes.
 def measures(u):
  target=orange(ref)&safe;mark=orange(u)&safe
  return {'true_pix':int(target.sum()),'model_pix':int(mark.sum()),'same_px_iou': round((target&mark).sum()/max(1,(target|mark).sum()),4),
   'off_gt3':int((mark&(edt(~target)>3)).sum()) if target.any() else int(mark.sum()),'miss_gt3':int((target&(edt(~mark)>3)).sum()) if mark.any() else int(target.sum())}
 res[k]={'n':int(safe.sum()),'best_control_fit':[measures(x) for x in col[1:]],'delta_albedo_p50_p95_p99':np.percentile(np.abs(col[2]-col[3]).mean(2)[safe],[50,95,99]).round(2).tolist(),'delta_MR_p50_p95_p99':np.percentile(np.abs(mr[1]-mr[0])[:,:,1:].mean(2)[safe],[50,95,99]).round(2).tolist()}
out={'sources':{'best':str(best),'geometryBest':g,'geometryParent':pg},'vistas':res};(o/'medidas.json').write_text(json.dumps(out,indent=2))
for tag,selections in [('cuerpo',[(k,(0,0,512,512)) for k in keys]),('detalle',[('right',(196,62,326,218)),('front',(83,122,429,233)),('back',(66,115,442,233)),('left',(194,354,319,475)),('right',(199,349,326,476)),('back',(166,18,343,127))])]:
 sw,sh=(172,188) if tag=='cuerpo' else (264,155)
 sheet=Image.new('RGB',(4*sw,len(selections)*sh),'#eee');dr=ImageDraw.Draw(sheet)
 for row,(k,box) in enumerate(selections):
  for col,u in enumerate(tiles[k]):
   im=u.crop(box);im.thumbnail((sw-4,sh-20));sheet.paste(im,(col*sw+(sw-im.width)//2,row*sh));dr.text((sw*col+4,sh*(row+1)-17),k+' | '+['foto','aprobado s/luz','control nativo','contradiccion'][col],fill='black')
 sheet.save(o/(tag+'.jpg'),quality=97)
