"""Synchronous physical regional gate. Never accepts an unreimported compound."""
from pathlib import Path
import hashlib,json,os,subprocess,tempfile
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from .measure import rgb,face_map,actual_taps,scene,srgb,classify
from .glb import export,verify
from .selection import rank,assembly,attribution
from .calibration import calibrate
from .runtime import render_views
from .policy import qualifies

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def material_offer(parent,src,A):
 doc=json.loads((src.parent/'proposal-atlas.json').read_text())
 snap=json.loads((parent/'snapshot.json').read_text())['sha256']
 if set(snap)!={'mesh.tmesh','albedo.f32','mr.f32','albedo.png','mr.png','checkpoint.glb'}:raise ValueError('incomplete snapshot')
 if sha(src)!=doc['proposal'] or doc['parent']!=snap or any(sha(parent/k)!=v for k,v in snap.items()):raise ValueError('proposal provenance mismatch')
 f=np.fromfile(src,'<f4').reshape(A.shape)
 if not np.isfinite(f).all() or f.min()<0 or f.max()>1:raise ValueError('invalid offered albedo')
 B=np.floor(f*255+.5).clip(0,255).astype('B')
 # Hold a distributed, deterministic UV anchor set outside every broad proposal.
 # Fit takes only genuinely unchanged interior pixels and excludes their surroundings.
 y,x=np.ogrid[:A.shape[0],:A.shape[1]];anchor=((x//96+2*(y//96))%5)==0
 pre=int((A!=B).any(2).sum());B[anchor]=A[anchor];return B,dict(source_sha256=doc['proposal'],review_steps=doc['reviewSteps'],anchor_texels=int(anchor.sum()),before_anchor=pre,changed=int((A!=B).any(2).sum()))
def run(parent,external,outfile):
 job=parent.parent;dest=job/'revision-ia-regional';dest.mkdir();case=json.loads((job/'request.json').read_text());views=list(filter(lambda k:k in case['references'],('front','left','back','right','top','bottom')))
 if outfile.exists() or outfile.is_symlink():raise FileExistsError(outfile)
 if not set(('front','left','back','right')).issubset(views) or set(views)!=set(case['references']):raise ValueError('Expected four to six registered reference keys')
 def record(name,obj):(dest/name).write_text(json.dumps(obj,indent=2))
 def stop(why):record('decision.json',dict(estado='conservar_padre',razon=why))
 A=rgb(parent/'albedo.png')
 B,report=material_offer(parent,external,A)
 record('oferta.json',report)
 if not report['changed']:return stop('oferta identidad')
 from observed_photos import unique_sources
 if len(unique_sources(case['references'],views))!=len(views):return stop('dos cámaras comparten una misma fotografía visible')
 rig,cams=calibrate(parent,job,dest,case,views,(A!=B).any(2))
 if rig is None:return stop('no hay suficiente material sin editar para calibrar la luz')
 cf=rig/'luces.json';alt=dest/'alterna.json';lamps=json.loads(cf.read_text())
 for v in lamps.values():
  cc=v['luces'];labels=[k for k in cc if k!='ambiente'];power=sum(cc[k] for k in labels)
  for k in labels:cc[k]*=.65
  cc['derecha']+=.35*power
 alt.write_text(json.dumps(lamps,indent=2))
 stages=[('nativa',512,cf),('alterna',512,alt),('intermedia',768,cf)]
 def render(tag,src,lab,n,light):
  target=dest/(tag+'-'+lab)
  render_views('material',src,job,cams(n),target,n,views,light)
 def pack(tag,image):
  p=dest/(tag+'.png');Image.fromarray(image.astype('B')).save(p);src=dest/(tag+'.glb');export(parent/'checkpoint.glb',p,src);verify(parent/'checkpoint.glb',src,p);return src
 face=face_map(job);src=pack('oferta',B);base=parent/'checkpoint.glb'
 for tag,file in [('padre',base),('oferta',src)]:
  for lab,n,light in stages:render(tag,file,lab,n,light)
 # Use true full-offer crossings to propose faces, not to accept the final compound.
 nfaces=int(face.max())+1;yes=np.zeros(nfaces,bool);veto=np.zeros(nfaces,bool)
 for k in views:
  cam=cams(512);uv=np.memmap(cam/(k+'.f32'),'f','r').reshape(512,512,4);ref=rgb(cam/(k+'-ref.png'))
  p,q=[scene(dest/(s+'-nativa'),k) for s in ('padre','oferta')];assert np.array_equal(p[...,3],q[...,3])
  m=nd.distance_transform_edt((p[...,3]>.99)&(uv[...,3]>0)&(np.asarray(Image.open(cam/(k+'-mask.png')).convert('L'))>232))>5
  ii,w=actual_taps(uv[...,:2].reshape(-1,2),face.shape);own=face.ravel()[ii];main=own[np.arange(len(ii)),w.argmax(1)];safe=(main>=0)&((w*(own==main[:,None])).sum(1)>.98)&m.ravel();idx=main[safe]
  e,t=[abs(srgb(im[...,:3])-ref).mean(2).ravel()[safe] for im in (p,q)];c=classify(e,t,20,2,np.ones(len(e),bool));yes[np.unique(idx[c['wrong_to_right']])]=True;veto[np.unique(idx[c['right_to_wrong']])]=True
 allowed=yes&~veto;sel=(face>=0)&allowed[np.maximum(face,0)];offer=np.where(sel[...,None],B,A)
 fallback=os.environ.get('PBR_DISJOINT_REVIEW')=='1'
 if not (A!=offer).any() and not fallback:return stop('sin cruces favorables respaldados en una cara')
 layers=lambda n:[(dest/'padre-nativa',dest/'oferta-nativa',True),(dest/'padre-alterna',dest/'oferta-alterna',False)] if n==512 else [(dest/'padre-intermedia',dest/'oferta-intermedia',True)]
 rows=[]
 if (A!=offer).any():
  rep,trial=rank(A,offer,B.astype(float),face,views,cams,layers,scene,collect=rows);record('ranking.json',rep)
 else:trial=None
 if trial is None and not fallback:return stop('sin cara que pase predicción en las dos escalas')
 def test_region(tag,image,blame=False,observe=None):
  candidate=pack(tag,image);changed=(A!=image).any(2).ravel()
  for lab,n,light in stages:render(tag,candidate,lab,n,light)
  results={};supports=[];veto=set()
  for lab,n,light in stages:
   tab={};cam=cams(n);win={512:7,768:11}[n];hp=lambda x:x-nd.uniform_filter(x,(win,win,1),mode='nearest');support=set()
   for k in views:
    p,q=scene(dest/('padre-'+lab),k),scene(dest/(tag+'-'+lab),k);assert np.array_equal(p[...,3],q[...,3]);ref=rgb(cam/(k+'-ref.png'))
    uv=np.memmap(cam/(k+'.f32'),'f','r').reshape(n,n,4);m=nd.distance_transform_edt((uv[...,3]>0)&(p[...,3]>.99)&(np.asarray(Image.open(cam/(k+'-mask.png')).convert('L'))>232))>5*n/512
    P,Q=[srgb(im[...,:3]) for im in (p,q)];e,t=[abs(im-ref).mean(2) for im in (P,Q)];c=classify(e,t,20,2,m);g=hp(ref)
    deta=m&(abs(hp(Q)-g).mean(2)>abs(hp(P)-g).mean(2)+3);col=m&(t>e+3)
    tab[k]=dict(gana=int(c['wrong_to_right'].sum()),pierde=int(c['right_to_wrong'].sum()),color_peor3=int(col.sum()),detalle_peor3=int(deta.sum()))
    if observe:
     if not m.any() or not all(np.isfinite(im).all() for im in (p,q,ref)):raise ValueError('invalid physical observations')
     observe(lab,k,dict(gana=c['wrong_to_right'],pierde=c['right_to_wrong'],color_peor3=col,detalle_peor3=deta),m&(abs(Q-P).max(2)>1))
    if blame:
     ii,w=actual_taps(uv[...,:2].reshape(-1,2),face.shape);own=np.where((w>0)&changed[ii],face.ravel()[ii],-1).reshape(n,n,4)
     su,ve=attribution(own,c['wrong_to_right'],(col|c['right_to_wrong']),deta,win)
     support|=su;veto|=ve
   if lab!='alterna':supports.append(support)
   results[lab]=tab
  record(tag+'-fisico.json',results)
  return qualifies(results,views),candidate,results,set.intersection(*supports)-veto
 good=False;from_fallback=False
 if trial is not None:
  if rows and len(set(row['face'] for row in rows))>1:
   combined=assembly(A,offer,face,rows);_,_,_,keep=test_region('union',combined,True)
   record('union-seleccion.json',dict(opciones=rows,con_soporte_sin_dano=sorted(keep)))
   if keep:trial=np.where(np.isin(face,list(keep))[...,None],combined,A).astype('B')
  good,candidate,results,_=test_region('compuesto',trial)
 if fallback and not good:
  from_fallback=True
  from .disjoint import audited
  # Preserve the predictor's rejected artifacts; never mistake them for the fallback.
  if trial is not None:
   for old in dest.glob('compuesto*'):old.rename(old.with_name('prediccion-vetada'+old.name[len('compuesto'):]))
  try:result=audited(parent,dest,cams,views,face,A,B,test_region,record)
  except (OSError,ValueError,KeyError,IndexError,subprocess.CalledProcessError) as error:
   record('disjoint-error.json',dict(type=type(error).__name__,message=str(error)))
   return stop('error al verificar la unión disjunta; se conserva el padre')
  if result is None:return stop('ninguna unión disjunta con soporte físico y de reserva')
  trial,candidate,results=result
  os.link(candidate,dest/'compuesto.glb');os.link(candidate.with_suffix('.png'),dest/'compuesto.png')
  record('compuesto-fisico.json',results)
  good=True
 record('fisico.json',results)
 if not good:return stop('la reimportación no confirmó ganancia segura')
 # Keep unedited float texels exact; set the selected ones to verified RGB8 texel centers.
 values=np.fromfile(parent/'albedo.f32','<f4').reshape(A.shape);changed=np.any(A!=trial,2);values[changed]=trial[changed]/255.
 decision=dict(estado='aplicar_solo_albedo',texeles=int(changed.sum()),padre=sha(base),candidato=sha(candidate))
 if from_fallback:
  decision['metodo']='disjoint-reserve'
  # Link a completed file in its own output filesystem, exclusively and last.
  with tempfile.NamedTemporaryFile(dir=outfile.parent) as tmp:
   values.astype('<f4').tofile(tmp);tmp.flush()
   record('decision.json',decision);os.link(tmp.name,outfile)
 else:
  with outfile.open('xb') as f:values.astype('<f4').tofile(f)
  record('decision.json',decision)
