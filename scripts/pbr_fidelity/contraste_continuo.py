"""Experimental, opt-in. Registered baseline job + separate Paint donor job + native cameras.
Outputs a comparison GLB only when supported surface edits survive; never replaces a source."""
from pathlib import Path
import numpy as np,json,argparse
from PIL import Image
from scipy.spatial import cKDTree
from revisar_modelo import mesh_check,camera_check,getmaps,need
from verify_comparison import read,verify
from export_comparison import export
from guided_value import apply as propose
from component_value import apply as smooth
from margen_coherente import run as pad
def fade(a,b,idx,pos,norm,radius=.025):
 if a.shape!=b.shape or a.ndim!=3 or a.shape[-1]!=3 or radius<=0:raise ValueError('Entradas de transición inválidas')
 v=[im.reshape(-1,3)[idx].astype('f') for im in (a,b)];d=v[1]-v[0];active=np.max(abs(d),axis=1)>1
 if not active.any() or active.all():return a.copy()
 scale=np.linalg.norm(np.ptp(pos,axis=0))
 if not np.isfinite(scale) or scale<=0:raise ValueError('Geometría degenerada')
 f=np.c_[pos/scale,.015*norm];ds=cKDTree(f[~active]).query(f[active],workers=3)[0];t=np.clip(ds/radius,0,1);t=t*t*(3-2*t)
 out=a.copy();out.reshape(-1,3)[idx[active]]=(v[0][active]+d[active]*t[:,None]).round().clip(0,255).astype('B')
 return out
def run(glb,job,donor,cams,out,perfiles=False):
 if not __debug__:raise ValueError('Python -O no admitido')
 glb,job,donor,cams,out=[p.resolve() for p in (glb,job,donor,cams,out)]
 need(not out.exists() and out.parent.is_dir() and not any(out.is_relative_to(p) for p in (job,donor,cams)),'Se requiere una salida nueva fuera de los trabajos')
 need(job!=donor,'El donante debe ser otro trabajo')
 mesh_check(glb,job);need(sum(v['guide'] for v in camera_check(job,cams).values())>=3,'Menos de tres guías registradas')
 for f in ('mesh.tmesh','index.bin','pos.bin','nrm.bin'):need((job/f).read_bytes()==(donor/f).read_bytes(),'Donante incompatible: '+f)
 base=job/'albedo.png';mr=job/'mr.png';alt=donor/'albedo.png';aa,mm=getmaps(*read(glb))
 need(base.read_bytes()==aa and mr.read_bytes()==mm,'El GLB no es la salida de este trabajo');out.mkdir()
 if aa==alt.read_bytes():rep=dict(estado='sin cambios: donante idéntico',texels=0)
 else:
  propose(job,cams,base,alt,out/'propuesta');smooth(job,cams,base,alt,out/'propuesta/albedo.png',out/'superficie',True,True,mr)
  load=lambda p:np.asarray(Image.open(p).convert('RGB'));a=load(base);idx=np.fromfile(job/'index.bin','i4');v=lambda f:np.fromfile(job/f,'f').reshape(-1,3)
  result=fade(a,load(out/'superficie/albedo.png'),idx,v('pos.bin'),v('nrm.bin'));ed=np.any(a!=result,2);known=np.fromfile(job/'coverage.bin','B').reshape(ed.shape)>0;need(not (ed&~known).any(),'El contraste alteraría zonas sin observación');n=int(ed.sum());rep=dict(estado='experimental' if n else 'sin cambios',texels=n)
  if n:
   interior=out/'interior.png';Image.fromarray(result).save(interior);pad(job,base,interior,out/'margen');color=out/'margen/albedo.png';dest=out/'experimental.glb'
   if perfiles:
    from perfil_silueta import refine
    src=load(color);bounded,views=refine(job,cams,a,src);rep['perfil_silueta']=dict(texels=int(np.any(bounded!=src,2).sum()),vistas=views)
    if rep['perfil_silueta']['texels']:
     adjusted=out/'perfil.png';Image.fromarray(bounded).save(adjusted);pad(job,color,adjusted,out/'margen-perfil');color=out/'margen-perfil/albedo.png'
   export(glb,color,dest);rep['verificacion']=verify(glb,dest,color)
 (out/'informe.json').write_text(json.dumps(rep,indent=2));return rep
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['glb','job','donor','cams','out']:p.add_argument(name,type=Path)
 p.add_argument("--perfiles",action="store_true",help="Ensayo: limitar sobrecontraste por perfiles registrados de silueta.")
 try:print(run(**vars(p.parse_args())))
 except (OSError,ValueError) as exc:raise SystemExit(str(exc))
