"""Revisión local reproducible de un ensayo PBR; nunca modifica el GLB de entrada.
Uso: revisar_modelo.py {validar,pintura,contraste,oclusion,incisiones} MODELO.glb JOB CAMARAS SALIDA_NUEVA
Las acciones requieren una malla pintada de Modelr y buffers de la misma geometría."""
from pathlib import Path
import argparse,hashlib,io,json,sys,subprocess
import numpy as np
from PIL import Image,ImageDraw
from material_vote import keys
from normal_ablation import read as geometry
from verify_comparison import read,verify
from export_comparison import export
from occlusion_repair import validate
def need(test,msg):
 if not test:raise ValueError(msg)
def getmaps(doc,buf):
 need(len(doc['materials'])==1 and len(doc['buffers'])==1,'Se requiere una sola malla/material con mapas embebidos')
 prim=doc['meshes'][0]['primitives'][0];need(prim.get('material',0)==0,'Material distinto del esperado')
 mat=doc['materials'][0]['pbrMetallicRoughness'];out=[]
 for k in ('baseColorTexture','metallicRoughnessTexture'):
  spec=mat[k];need(spec.get('texCoord',0)==0 and not spec.get('extensions'),'UV transformada o secundaria no admitida')
  im=doc['images'][doc['textures'][spec['index']]['source']];v=doc['bufferViews'][im['bufferView']];off=v.get('byteOffset',0)
  need(im['mimeType']=='image/png' and v.get('buffer',0)==0,'El mapa debe ser un PNG interno')
  data=buf[off:off+v['byteLength']]
  with Image.open(io.BytesIO(data)) as img:
   need(img.size==(2048,2048) and img.format=='PNG','Formato de mapa no validado')
   if 'A' in img.getbands():need(img.getchannel('A').getextrema()==(255,255),'No se admite un material translúcido')
  out.append(data)
 return out
def mesh_check(glb,job):
 arr,faces=geometry(glb);raw=np.fromfile(job/'mesh.tmesh','<u4');nv,nf=map(int,raw[:2])
 need(len(raw)==2+nv*8+nf*3,'tmesh truncada')
 for k,start,end,n in [('POSITION',0,3,3),('NORMAL',3,6,3),('TEXCOORD_0',6,8,2)]:
  need(np.array_equal(raw[2+nv*start:2+nv*end].view('<f4').reshape(nv,n),arr[k]),'Malla incompatible: '+k)
 need(np.array_equal(raw[2+8*nv:].reshape(nf,3),faces),'Topología u orden de triángulos incompatible')
 return [nv,nf]
def camera_check(job,cams):
 idx=np.fromfile(job/'index.bin','<i4');pos=np.fromfile(job/'pos.bin','<f4').reshape(-1,3)
 result={}
 for i,k in enumerate(keys):
  uv=np.fromfile(cams/f'{k}.f32','<f4').reshape(-1,4);o=np.fromfile(job/f'view{i}.bin','<f4').reshape(-1,8)
  need(len(uv)==512**2 and len(o)==len(uv),'Se requieren cámaras 512 de esta generación')
  ok=uv[:,3]>0;need(np.array_equal(ok,o[:,7]>0) and np.max(abs(uv[ok,2]-o[ok,6]))<2e-5,'No coinciden silueta/profundidad: '+k)
  pix=np.flatnonzero(ok)[::37];x,y=np.rint(uv[pix,:2]*2047).astype(int).T
  j=np.searchsorted(idx,y*2048+x).clip(0,len(idx)-1);hit=idx[j]==y*2048+x
  need(hit.mean()>.90,'UV fuera de la malla: '+k)
  err=np.linalg.norm(pos[j[hit]]-o[pix[hit],:3],axis=1);p95=float(np.percentile(err,95))
  need(p95<.003,'Posiciones UV incompatibles: '+k)
  ref=cams/f'{k}-ref.png';mask=cams/f'{k}-mask.png';need(ref.exists()==mask.exists(),'Guía o máscara incompleta: '+k)
  if ref.exists():
   for f in (ref,mask):
    with Image.open(f) as im:need(im.size==(512,512),'Guía/máscara mal dimensionada: '+k)
  result[k]={'samples':len(pix),'hit':round(float(hit.mean()),4),'position_p95':round(p95,7),'guide':ref.exists()}
 return result
def run(action,glb,job,cams,out):
 if not __debug__:raise ValueError('Ejecutar Python sin -O')
 glb,job,cams,out=[p.resolve() for p in (glb,job,cams,out)]
 need(not out.exists() and out.parent.is_dir(),'La carpeta de salida debe ser nueva, dentro de una carpeta existente')
 need(not out.is_relative_to(job) and not out.is_relative_to(cams),'No escribir dentro de las capturas fuente')
 mesh=mesh_check(glb,job);cam=camera_check(job,cams);doc,buf=read(glb);maps=getmaps(doc,buf);del buf
 if action=='incisiones':
  from bake_incisions import preflight
  preflight(job);need(any(v['guide'] for v in cam.values()),'Se necesita al menos una guía registrada')
 if action=='pintura':need(all(v['guide'] for v in cam.values()),'Esta variante de difusión sólo está validada con seis guías reales')
 if action=='contraste':need(sum(v['guide'] for v in cam.values())>=3,'Se requieren al menos tres guías')
 if action in ('pintura','contraste'):
  need((job/'albedo.png').is_file() and (job/'mr.png').is_file(),'Faltan los mapas emitidos al final del trabajo')
 out.mkdir();base=out/'base.png';mr=out/'base-mr.png';base.write_bytes(maps[0]);mr.write_bytes(maps[1]);del maps
 missing=validate(job,cams,base);summary={'accion':action,'modelo':str(glb),'job':str(job),'camaras':str(cams),'malla':mesh,'validacion':cam,'etapas_ausentes':missing}
 if action=='pintura':
  import compose,guide_lines,unsupported_marks,finish_witness
  c=out/'vistas';color=job/'albedo.png'
  compose.compose(color,cams,c,[color])
  for k in keys:
   for end in ('.f32','-ref.png','-mask.png'):(c/(k+end)).symlink_to(cams/(k+end))
  guide_lines.main(c,out/'trazos',job,color,True,True)
  unsupported_marks.run(c,out/'marcas',job,color,True,True)
  compose.compose(color,c,out/'combinada',[out/'trazos/albedo.png',out/'marcas/albedo.png'])
  color=out/'combinada/albedo.png';finish=out/'combinada/mr.png';finish_witness.main(job,c,out/'marcas',finish)
 elif action=='contraste':
  from guided_value import apply as scope
  from component_value import apply as smooth
  alternate=job/'albedo.png';scope(job,cams,base,alternate,out/'propuesta')
  smooth(job,cams,base,alternate,out/'propuesta/albedo.png',out/'combinada',True,True,mr)
  color=out/'combinada/albedo.png';finish=None
 elif action=='incisiones':
  from bake_incisions import run as restore
  summary['incisiones']=restore(job,cams,base,out/'restauracion');color=out/'restauracion/albedo.png';finish=None
 elif action=='oclusion':
  color=out/'albedo.png';report=subprocess.run([sys.executable,str(Path(__file__).with_name('occlusion_repair.py')),str(job),str(cams),str(base),'--out',str(color)],check=True,capture_output=True,text=True)
  summary['oclusion']=json.loads(report.stdout);finish=None
 if action!='validar':
  from material_ablation import audit
  from guide_audit import main as score
  result=out/'experimental.glb';export(glb,color,result,finish);summary['mapas']=verify(glb,result,color,finish)
  score(cams,base,color,out/'frente-a-guias')
  audit(job/'mesh.tmesh',base,mr,color,finish or mr,out/'luz-fija','18,53;32,155;-37,285',330)
 summary['estado']='verificado';(out/'informe.json').write_text(json.dumps(summary,indent=2));print(out/'informe.json')
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['validar','pintura','contraste','oclusion','incisiones'])
 for k in ['glb','job','cams','out']:p.add_argument(k,type=Path)
 try:run(**vars(p.parse_args()))
 except (ValueError,OSError) as exc:raise SystemExit(str(exc))
