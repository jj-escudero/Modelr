"""Re-register and re-render a *fixed* trial at unseen spatial scales. Diagnostics
only: never publishes texture bytes, selects patches, or changes the fitter."""
import argparse, json,subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from .measure import classify,scene,srgb,rgb,finite_frame
from .runtime import executable,render_views
from .gate import sha
from .glb import verify,verify_native_repack

def measure(p,q,ref,visible,n):
 finite_frame(p);finite_frame(q)
 if p.shape!=q.shape or ref.shape!=p.shape[:2]+(3,) or not np.isfinite(ref).all() or visible.shape!=p.shape[:2] or visible.dtype!=bool:raise ValueError('invalid registered comparison')
 if not np.array_equal(p[...,3],q[...,3]):raise ValueError('silhouette changed')
 m=nd.distance_transform_edt(visible&(p[...,3]>.99))>5*n/512
 if not m.any():raise ValueError('no independent visible observations')
 P,Q=[srgb(t[...,:3]) for t in (p,q)];e,t=[abs(im-ref).mean(2) for im in (P,Q)]
 c=classify(e,t,20,2,m);g=c['wrong_to_right'];l=c['right_to_wrong']
 win=max(3,2*int(np.floor(3.5*n/512))+1)
 hp=lambda x:x-nd.uniform_filter(x,(win,win,1),mode='nearest')
 h=hp(ref);detail=abs(hp(Q)-h).mean(2)-abs(hp(P)-h).mean(2)
 return dict(visible=int(m.sum()),gains=int(g.sum()),losses=int(l.sum()),
    stayed_right=int(c['stayed_right'].sum()),stayed_wrong=int(c['stayed_wrong'].sum()),ambiguous=int(c['ambiguous'].sum()),
    crossed_error_improvement=float((e-t)[g].sum()),crossed_error_regression=float((t-e)[l].sum()),
    worse_color_over3=int((m&(t>e+3)).sum()),worse_detail_over3=int((m&(detail>3)).sum()),detail_window=win)
def same_surface(cache,snapshot):
 # The registration cache omits the final Paint normals. Material normals are
 # evidenced by the immutable checkpoint GLB; only positions affect framing.
 a,b=(np.fromfile(path,'<u4') for path in (cache,snapshot))
 if a.shape!=b.shape or len(a)<2 or not np.array_equal(a[:2],b[:2]):return False
 nv,nf=map(int,a[:2])
 return len(a)==2+nv*8+3*nf and np.array_equal(a[:2+nv*3],b[:2+nv*3]) and np.array_equal(a[2+nv*6:],b[2+nv*6:])
def run(parent,glb,png,light,out,sizes=(1024,1280,1536),native_repack=False):
 job=parent.parent;requests=job/'request.json';refs=json.loads(requests.read_text())['references'];snap=json.loads((parent/'snapshot.json').read_text())['sha256']
 if any(sha(parent/k)!=v for k,v in snap.items()) or not same_surface(job/'mesh.tmesh',parent/'mesh.tmesh'):raise ValueError('snapshot mismatch')
 if not set(('front','left','back','right'))<=set(refs) or set(json.loads(light.read_text()))!=set(refs):raise ValueError('missing frozen lights or references')
 if not sizes or len(set(sizes))!=len(sizes) or not set(sizes)<={1024,1280,1536}:raise ValueError('unsupported independent scale')
 from observed_photos import require_distinct_photos
 require_distinct_photos(refs.values())
 src=parent/'checkpoint.glb';(verify_native_repack if native_repack else verify)(src,glb,png);out.mkdir();doc=dict(native_repack=native_repack,parent=sha(src),candidate=sha(glb),lights=sha(light),guideSHA256={k:sha(Path(v)) for k,v in refs.items()},scales={})
 for n in sizes:
  dest=out/str(n);dest.mkdir();cam=dest/'registered'
  with (dest/'register.log').open('xb') as log:subprocess.run([executable('NATIVE_REVIEW_CAMERAS'),parent,requests,cam,str(n)],stdout=log,stderr=subprocess.STDOUT,check=True)
  reg=json.loads((cam/'registration.json').read_text())
  if not (reg['size']==n and reg['guideSHA256']==doc['guideSHA256'] and reg['requestSHA256']==sha(requests) and reg['albedoSHA256']==snap['albedo.png'] and reg['meshSHA256']==snap['mesh.tmesh']):raise ValueError('invalid independent registration')
  for tag,path in [('parent',src),('candidate',glb)]:render_views('material',path,job,cam,dest/tag,n,list(refs),light)
  tab={}
  for k in refs:
   v=np.memmap(cam/(k+'.f32'),'<f4','r',shape=(n,n,4));vis=(v[...,3]>0)&(np.asarray(Image.open(cam/(k+'-mask.png')).convert('L'))>232)
   tab[k]=measure(scene(dest/'parent',k),scene(dest/'candidate',k),rgb(cam/(k+'-ref.png')),vis,n)
  doc['scales'][n]=tab
  (dest/'metrics.json').write_text(json.dumps(tab,indent=2))
 doc['all_scales_supported']=all(any(v['gains'] for v in table.values()) and not any(v['losses'] or v['worse_color_over3'] or v['worse_detail_over3'] for v in table.values()) for table in doc['scales'].values())
 (out/'audit.json').write_text(json.dumps(doc,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['parent','glb','png','lights','new_output']:p.add_argument(name,type=Path)
 p.add_argument('--native-repack',action='store_true',help='check a real native export rather than a gate append')
 a=p.parse_args();run(*(v.resolve() for v in [a.parent,a.glb,a.png,a.lights,a.new_output]),native_repack=a.native_repack)
