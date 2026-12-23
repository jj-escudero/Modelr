"""Planificar o ejecutar una repetición local de una generación de Modelr.
listar y plan no generan ni escriben nada. ejecutar necesita Metal local."""
from pathlib import Path
import argparse,sys,subprocess,json
from revisar_modelo import mesh_check,getmaps
from verify_comparison import read
ROOT=Path(__file__).resolve().parents[2];S=Path(__file__).resolve().parent
APP=Path.home()/'Library/Application Support/Modelr-Multiview'
def records(app):
 data=json.loads((app/'projects.json').read_bytes())
 for row in data:
  for g in row.get('generationsRaw',[]):
   if g.get('kindRaw')=='paint':yield row,g
def local(folder,name):
 if not isinstance(name,str) or Path(name).name!=name:raise ValueError('Nombre de archivo de historial no válido')
 p=(folder/name).resolve();p.relative_to(folder.resolve());return p
def preset(g):
 required={'paintModelRaw':'large','paintResRaw':512,'paintStepsRaw':10,'paintTexRaw':2048,'paintSuperresRaw':False,'paintDenseBakeUsedRaw':False,'paintProjectedReferencesRaw':False,'paintOcclusionRepairUsedRaw':True,'paintPreservedUVRaw':False}
 return [k for k,v in required.items() if k not in g or g[k]!=v]
def generation(project,gid,app):
 matches=[(r,g) for r,g in records(app) if r['id']==project and g['id']==gid]
 if len(matches)!=1:raise ValueError('No se encuentra una única generación pintada con esos dos IDs')
 return matches[0]
def plan(project,gid,glb,dest,action,variant,prior,app):
 r,g=generation(project,gid,app);folder=app/'projects'/project;refs=g.get('multiViewImagesRaw',{})
 if preset(g):raise ValueError('Preset no verificado o campos ausentes: '+', '.join(preset(g)))
 if action=='pintura' and variant=='base':raise ValueError('pintura en este flujo compara una variante de difusión, no la repetición idéntica')
 if action=='oclusion' and variant!='base':raise ValueError('Para diagnosticar oclusión usar las observaciones de la generación original (--variante base)')
 if action=='contraste' and variant=='base':raise ValueError('Contraste necesita una generación secundaria distinta del original')
 if g.get('paintDiffusionReferenceCountRaw')!=len(refs)+1:raise ValueError('Inconsistencia en el número de guías')
 if variant!='base' and set(refs)!={'left','back','right','top','bottom'}:raise ValueError('Variante ensayada con las seis guías reales; no duplicar vistas ausentes')
 for name in [g['inputFileName'],*refs.values(),g['meshFileName'],g['paintedTextureFileName'],g['paintedMRFileName']]:
  if not local(folder,name).is_file():raise ValueError('Falta archivo local: '+str(name))
 shape=next((x for x in r['generationsRaw'] if x['id']==g['sourceShapeID']),None)
 if not shape or not local(folder,shape.get('meshFileName')).is_file():raise ValueError('Falta la malla de Shape original')
 doc,buf=read(glb);a,b=getmaps(doc,buf);del buf
 # Compare bytes of all GLB mesh semantics with the exact archived paint mesh, not a filename.
 from normal_ablation import read as geom
 import numpy as np
 arr,f=geom(glb);w=np.fromfile(local(folder,g['meshFileName']),'<u4');nv,nf=map(int,w[:2])
 if len(w)!=2+8*nv+3*nf:raise ValueError('Malla no válida')
 for attr,start,end,n in [('POSITION',0,3,3),('NORMAL',3,6,3),('TEXCOORD_0',6,8,2)]:
  if not np.array_equal(arr[attr],w[2+nv*start:2+nv*end].view('<f4').reshape(nv,n)):raise ValueError('GLB no corresponde a esta generación: '+attr)
 if not np.array_equal(f,w[2+nv*8:].reshape(nf,3)):raise ValueError('GLB con otra topología')
 same=(a==local(folder,g['paintedTextureFileName']).read_bytes() and b==local(folder,g['paintedMRFileName']).read_bytes())
 if not same and not prior:raise ValueError('Los mapas no coinciden con el historial. Sólo aceptar una copia con reparaciones conocidas mediante --base-ya-reparada')
 if dest.exists() or not dest.parent.is_dir():raise ValueError('La carpeta de ensayo debe ser nueva')
 dest=dest.resolve();glb=glb.resolve();dest.relative_to(dest.anchor)
 if dest.is_relative_to(app.resolve()):raise ValueError('No escribir en el historial o datos de Modelr')
 native=dest/'native';camera=dest/'camaras';job=dest/'job';variant_dir=dest/'experimental'
 commands=[['bash',str(S/'build.sh'),str(native)]]
 if variant!='base':commands.append(['bash',str(S/'diffusion/build.sh'),str(variant_dir),variant])
 commands += [[str(native/'cameras'),project,gid,str(camera)],[str((native if variant=='base' else variant_dir)/'replay'),project,gid,str(job)],
              [sys.executable,str(S/'revisar_modelo.py'),action,str(glb),str(job),str(camera),str(dest/'resultado')]]
 return {'proyecto':project,'generacion':gid,'malla':[nv,nf],'semilla':g['paintSeedRaw'],'guias':['front',*sorted(refs)],'glb_es_archivo_original':same,'variante':variant,'accion':action,'cwd':str(ROOT),'comandos':commands}
def main():
 p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='op',required=True);sp.add_parser('listar')
 for op in ('plan','ejecutar'):
  q=sp.add_parser(op);q.add_argument('proyecto');q.add_argument('generacion');q.add_argument('glb',type=Path);q.add_argument('salida',type=Path)
  q.add_argument('--accion',required=True,choices=['pintura','contraste','oclusion']);q.add_argument('--variante',required=True,choices=['base','spatial','interior','narrow']);q.add_argument('--base-ya-reparada',action='store_true')
 a=p.parse_args()
 if a.op=='listar':
  for r,g in records(APP):print(json.dumps({'proyecto':r['id'],'generacion':g['id'],'nombre':r.get('name'),'guias':g.get('paintDiffusionReferenceCountRaw'),'semilla':g.get('paintSeedRaw'),'campos_fuera_del_preset':preset(g)},ensure_ascii=False))
  return
 result=plan(a.proyecto,a.generacion,a.glb,a.salida,a.accion,a.variante,a.base_ya_reparada,APP)
 if a.op=='plan':print(json.dumps(result,indent=2));return
 if not (ROOT/'.derived/Build/Products/Debug/Modelr Multiview.app/Contents/Resources/app_worker.py').is_file():raise ValueError('Falta la compilación Debug del checkout y sus recursos PBR')
 a.salida.mkdir();(a.salida/'plan.json').write_text(json.dumps(result,indent=2))
 for cmd in result['comandos']:subprocess.run(cmd,cwd=ROOT,check=True)
 print(a.salida/'resultado/informe.json')
if __name__=='__main__':
 try:main()
 except (OSError,ValueError,KeyError) as e:raise SystemExit(str(e))
