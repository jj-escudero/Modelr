"""Generate an unlit camera preview and a selection template bound to this exact asset; does not paint it."""
from costura_local import *
def prepare(glb,job,out,el,az,size):
 need(not out.exists() and out.parent.is_dir(),'La carpeta debe ser nueva')
 need(not out.resolve().is_relative_to(job.resolve()),'No escribir dentro del historial')
 need(128<=size<=1200 and np.isfinite(el) and np.isfinite(az) and -90<=el<=90,'Cámara no admitida')
 mesh_check(glb,job);a,_=getmaps(*read(glb));cam=raster(job/'mesh.tmesh',el,az,size)
 im=render(*cam,np.asarray(Image.open(io.BytesIO(a)).convert('RGB')).astype('f'))
 cfg=dict(camara=[el,az,size],trazos_xy=[],radio_fraccion_diagonal=.04,mismo_material=False,malla_sha256=sha((job/'mesh.tmesh').read_bytes()),albedo_sha256=sha(a))
 out.mkdir();im.save(out/'vista.png');(out/'seleccion.json').write_text(json.dumps(cfg,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['glb','job','out']:p.add_argument(name,type=Path)
 p.add_argument('--elevacion',type=float,default=0);p.add_argument('--azimut',type=float,default=180);p.add_argument('--tamano',type=int,default=700)
 a=p.parse_args()
 try:prepare(a.glb,a.job,a.out,a.elevacion,a.azimut,a.tamano)
 except (ValueError,OSError) as exc:raise SystemExit(str(exc))
