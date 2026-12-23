"""Experimental, guided correction of ONE artist-confirmed same-material seam. No reference projection."""
import argparse,hashlib,io,json,tempfile
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from revisar_modelo import mesh_check,getmaps,need
from verify_comparison import read,verify
from export_comparison import export
from material_vote import rgb
from oblique import raster,render
from surface_brush import apply,weld
def sha(x):return hashlib.sha256(x).hexdigest()
def config(s):
 need(isinstance(s,dict),'Se requiere JSON');cam=s.get('camara');st=s.get('trazos_xy');r=s.get('radio_fraccion_diagonal')
 need(isinstance(cam,list) and len(cam)==3 and type(cam[2]) is int and 128<=cam[2]<=1200,'Cámara incorrecta')
 finite=lambda v:type(v) in (float,int) and np.isfinite(v)
 need(all(finite(v) for v in cam[:2]) and -90<=cam[0]<=90,'Ángulos no válidos')
 need(finite(r) and 0<r<=.1,'Radio fuera de escala');need(isinstance(st,list) and 1<=len(st)<=32,'Se necesita un trazo')
 for line in st:
  need(isinstance(line,list) and 2<=len(line)<=256 and all(isinstance(p,list) and len(p)==2 and all(type(v) is int and 0<=v<cam[2] for v in p) for p in line),'Coordenada fuera de la vista')
  need(len(set(map(tuple,line)))>=2,'Trazo sin longitud')
 need(s.get('mismo_material') is True,'Falta la confirmación de continuidad de material')
 return s
def main(glb,job,donor,selection,out,lock=None,unilateral=False):
 need(not out.exists() and out.parent.is_dir(),'La carpeta de salida debe ser nueva')
 need(not any(out.resolve().is_relative_to(p.resolve()) for p in (job,donor)), 'No escribir dentro de las capturas fuente')
 cfg=config(json.loads(selection.read_text()));mesh_check(glb,job)
 mesh=(job/'mesh.tmesh').read_bytes();need(sha(mesh)==cfg.get('malla_sha256'),'Selección de otra malla')
 doc,buf=read(glb);a,m=getmaps(doc,buf);del buf
 need(sha(a)==cfg.get('albedo_sha256'),'Selección de otra versión del color')
 need((donor/'mesh.tmesh').read_bytes()==mesh,'Malla/UV del donante distinta')
 with Image.open(donor/'albedo.png') as im:need(im.format=='PNG' and im.size==(2048,2048) and im.mode in ('RGB','RGBA') and ('A' not in im.getbands() or im.getchannel('A').getextrema()==(255,255)), 'Donante no compatible')
 idx=np.fromfile(job/'index.bin','<i4')
 need(len(idx)>0 and idx[0]>=0 and idx[-1]<2048**2 and np.all(np.diff(idx)>0),'Índice UV inválido')
 for n in ('pos','nrm'):
  t=np.fromfile(job/(n+'.bin'),'<f4');need(t.size==3*len(idx) and np.isfinite(t).all(),'Buffer inválido: '+n)
 if lock:
  with Image.open(lock) as im:need(im.mode=='L' and im.size==(2048,2048),'Protección debe ser un PNG L de 2048')
 cam=raster(job/'mesh.tmesh',*cfg['camara']);base=np.asarray(Image.open(io.BytesIO(a)).convert('RGB')).astype('f')
 for line in cfg['trazos_xy']:
  pts=np.vstack([np.linspace(u,v,1+int(np.linalg.norm(np.subtract(u,v)))).round().astype(int) for u,v in zip(line,line[1:])]);need(cam[1][pts[:,1],pts[:,0]].mean()>.8,'Trazo sin apoyo suficiente en la silueta')
 out.mkdir();(out/'seleccion.json').write_text(json.dumps(cfg,indent=2));preview=render(*cam,base);draw=ImageDraw.Draw(preview)
 for line in cfg['trazos_xy']:draw.line([tuple(p) for p in line],fill=(70,245,200),width=2)
 preview.save(out/'seleccion.png')
 with tempfile.TemporaryDirectory() as temp:
  t=Path(temp);color=t/'base.png';finish=t/'mr.png';color.write_bytes(a);finish.write_bytes(m)
  if lock is None:lock=t/'proteccion.png';Image.new('L',(2048,2048),0).save(lock)
  if unilateral:
   from seam_witness import repair
   dest=out/'unilateral.png'
   repair(job,color,finish,donor/'albedo.png',selection,dest,lock)
  else:
   apply(job,color,finish,donor/'albedo.png',donor/'mesh.tmesh',lock,selection,out/'local')
   weld(job,out/'local/albedo.png',finish,selection,lock,out/'costura')
   dest=out/'costura/albedo.png'
  b=rgb(dest);protected=np.asarray(Image.open(lock))!=0
  need(np.array_equal(base[protected],b[protected]),'Cambió una zona protegida')
  changed=int(np.any(b!=base,axis=2).sum())
  report=dict(estado='sin cambios')
  if changed or not unilateral:
   result=out/'experimental.glb';export(glb,dest,result);report=verify(glb,result,dest);report['estado']='exportado'
  report.update(metodo='unilateral' if unilateral else 'brocha',texels=changed,proteccion=int(protected.sum()),origen=str(glb),acabado_sha256=sha(m));(out/'informe.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 for k in ['glb','job','donor','selection','out']:p.add_argument(k,type=Path)
 p.add_argument('--lock',type=Path)
 p.add_argument('--unilateral',action='store_true',help='Solo reparar el lado con anomalía respaldada por su interior y un donante; no suavizar la zona')
 try:main(**vars(p.parse_args()))
 except (ValueError,OSError) as exc:raise SystemExit(str(exc))
