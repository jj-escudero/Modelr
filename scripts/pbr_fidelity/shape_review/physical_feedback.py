"""Experimental, current-parent-only finite differences for latent albedo feedback."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from physical_gate.calibration import calibrate
from physical_gate.glb import export,verify
from physical_gate.measure import scene,srgb,rgb,actual_taps
from physical_gate.runtime import render_views
from physical_gate.audit_scales import same_surface
from plan_surface_references import camera,VIEWS,digest,unit
from side_guide_geometry import compare_side_views

def editable(shape):
 y,x=np.ogrid[:shape[0],:shape[1]]
 return ((x//96+2*(y//96))%5)!=0

def consensus(valid,deltas):
 v=np.stack(valid);z=np.stack(deltas)
 if not np.isfinite(z).all():raise ValueError('nonfinite observations')
 n=v.sum(0);lo=np.where(v[...,None],z,np.inf).min(0);hi=np.where(v[...,None],z,-np.inf).max(0)
 avg=(z*v[...,None]).sum(0)/n.clip(1)[...,None]
 use=(n>=2)&((hi-lo)<6+.30*abs(avg)).all(2)&(abs(avg)>2).any(2)
 return np.where(use[...,None],avg.clip(-12,12)/255,0).astype('<f4'),(nd.gaussian_filter(use.astype('f'),.8)*use).astype('<f4'),n

def active_tiles(weights,delta):
 return [[y//8,x//8] for y in range(0,385,64) for x in range(0,385,64)
  if (w:=weights[y+16:y+112,x+16:x+112]).sum()>=16 and np.any(w[...,None]*delta[y+16:y+112,x+16:x+112])]

def abstain(out,why):
 (out/'abstention.json').write_text(json.dumps({'reason':why}));return None

def feedback(parent,cams,neural):
 job=parent.parent;out=neural/'physical-observations';out.mkdir()
 req=json.loads((job/'request.json').read_text());refs=req['references'];snap=json.loads((parent/'snapshot.json').read_text())['sha256']
 doc=json.loads((neural/'inputs.json').read_text());photos={k:digest(Path(v)) for k,v in refs.items()}
 if (req.get('denseMesh') is not None or not set(VIEWS[:4])<=set(refs)<=set(VIEWS) or
     not same_surface(job/'mesh.tmesh',parent/'mesh.tmesh') or doc['parentSHA256']!=snap or
     any(digest(parent/f)!=h for f,h in snap.items()) or doc['guideSHA256']!=photos or
     doc['cameraRegistration']!=digest(cams/'registration.json')):raise ValueError('feedback provenance mismatch')
 a=rgb(parent/'albedo.png');edit=editable(a.shape[:2]);views=[k for k in VIEWS if k in refs]
 rig,bank=calibrate(parent,job,out,req,views,edit,sizes=(512,))
 if rig is None:return abstain(out,'insufficient unchanged light anchors')
 cam=bank(512);light=rig/'luces.json';geom={};rays={}
 for i,k in enumerate(VIEWS):
  for suffix in (('.f32','-ref.png','-mask.png') if k in refs else ('.f32',)):
   if digest(cam/(k+suffix))!=digest(cams/(k+suffix)):raise ValueError('inconsistent fresh camera '+k)
  v=np.memmap(job/f'view{i}.bin','<f4','r',shape=(512,512,8));ray=np.memmap(cam/(k+'.f32'),'<f4','r',shape=(512,512,4))
  geom[k]=v;rays[k]=ray;hit=v[...,7]>0
  if not np.array_equal(hit,ray[...,3]>0) or not np.allclose(v[...,6][hit],ray[...,2][hit],atol=2e-5,rtol=0):raise ValueError('stale geometry '+k)
  for t,val in [('p',.5-v[...,:3]/1.15),('n',.5*(1+v[...,3:6]))]:
   ctl=np.memmap(neural/'capsule'/(k+'-'+t+'.f32'),'<f4','r',shape=(512,512,3))
   if not np.allclose(ctl,np.where(hit[...,None],val.clip(0,1),1),atol=2e-6,rtol=0):raise ValueError('control misalignment')
  if k in refs:
   rgba=np.asarray(Image.open(neural/'capsule'/(k+'.png')).convert('RGBA'))
   if not np.array_equal(rgba[...,:3],rgb(cam/(k+'-ref.png'))) or not np.array_equal(rgba[...,3],np.asarray(Image.open(cam/(k+'-mask.png')).convert('L'))):raise ValueError('unaligned guide')
 side=compare_side_views({k:np.asarray(Image.open(refs[k]).convert('RGBA'))[...,3]>127 for k in ('left','right')},{k:rays[k][...,3]>0 for k in ('left','right')})
 # Two copies of the same pixels (even with different PNG encodings) cannot vote twice.
 from observed_photos import unique_sources
 sources=[k for k in unique_sources(refs,views) if not (k in ('left','right') and side['status']=='contradicted')]
 if len(sources)<2:return abstain(out,'fewer than two distinct, geometrically plausible photographs')
 render_views('material',parent/'checkpoint.glb',job,cam,out/'parent',512,sources,light if len(sources)==len(views) else restricted_light(light,sources,out))
 used_light=light if len(sources)==len(views) else out/'subset-lights.json'
 for sign,name in [(-1,'minus'),(1,'plus')]:
  pic=out/(name+'.png');Image.fromarray(np.clip(a+sign*12*edit[...,None],0,255).astype('B')).save(pic)
  glb=out/(name+'.glb');export(parent/'checkpoint.glb',pic,glb);verify(parent/'checkpoint.glb',glb,pic)
  render_views('material',glb,job,cam,out/name,512,sources,used_light)
 return evidence(parent,neural,out,cam,used_light,sources,side,views,geom,rays,edit,a,photos,snap)

def evidence(parent,neural,out,cam,used_light,sources,side,views,geom,rays,edit,a,photos,snap):
 from physical_gate.measure import face_map
 # Triangle owner is only an additional veto; insufficient coverage, different UV
 # islands, unfavorable normal/depth or a nearby occluding surface cannot vote.
 faces=face_map(parent.parent);owners={};target_edit={}
 for key in VIEWS:
  ray=rays[key];ii,ww=actual_taps(ray[...,:2].reshape(-1,2),faces.shape);fs=faces.ravel()[ii];main=fs[np.arange(len(fs)),ww.argmax(1)]
  owners[key]=np.where((main>=0)&((ww*(fs==main[:,None])).sum(1)>.98),main,-1).reshape(512,512)
  ii,ww=actual_taps(ray[...,:2].reshape(-1,2),edit.shape);target_edit[key]=((ww==0)|edit.ravel()[ii]).all(1).reshape(512,512)
 sides={}
 for k in sources:
  v=geom[k];ray=rays[k];m,p,q=[scene(out/name,k) for name in ('minus','parent','plus')]
  if not (np.array_equal(m[...,3],p[...,3]) and np.array_equal(q[...,3],p[...,3]) and all(np.isfinite(im).all() for im in (m,p,q))):raise ValueError('invalid physical renders')
  photo=rgb(cam/(k+'-ref.png'));fg=np.asarray(Image.open(cam/(k+'-mask.png')).convert('L'))/255;g=camera(v,fg,k)
  M,P,Q=[srgb(img[...,:3]) for img in (m,p,q)];dl=(P-M)/12;dr=(Q-P)/12;mean=.5*(dr+dl)
  ix,w=actual_taps(ray[...,:2].reshape(-1,2),edit.shape)
  # Every nonzero tap must be edited with symmetric unclipped +/-12 in every channel.
  unclipped=edit&(a.min(2)>=12)&(a.max(2)<=243)
  genuine=((w==0)|unclipped.ravel()[ix]).all(1).reshape(512,512)
  prior=rgb(neural/'prior'/(k+'-albedo.png'))
  cond=(dl>.15)&(dr>.15)&(np.minimum(dl,dr)>.55*np.maximum(dl,dr))&(prior>18)&(prior<237)
  ok=nd.binary_erosion(g['inside']&genuine&(p[...,3]>.995)&cond.all(2)&(abs(g['normal']@g['eye'])>.38),iterations=2)
  sides[k]=(g,ok,(photo-P)/mean.clip(.15))
 target=out/'feedback';target.mkdir();rows={};tiles={}
 for k in VIEWS:
  v=geom[k];P=v[...,:3];N=unit(v[...,3:6]);hit=v[...,7]>0;valid=[];deltas=[]
  for key,(g,ok,delta) in sides.items():
   pos=P@g['matrix'][:3]+g['matrix'][3];y,x=pos[...,0],pos[...,1];iy=np.rint(y).astype(int).clip(0,511);ix=np.rint(x).astype(int).clip(0,511)
   reliable=hit&(x>=0)&(y>=0)&(x<=511)&(y<=511)&ok[iy,ix]&(np.linalg.norm(P-g['position'][iy,ix],axis=2)<.0045)&((N*g['normal'][iy,ix]).sum(2)>.93)&(abs(N@g['eye'])>.38)
   reliable &= target_edit[k]&(owners[k]>=0)&(owners[k]==owners[key][iy,ix])&(abs(pos[...,2]-geom[key][iy,ix,6])<.003)
   valid.append(reliable);deltas.append(delta[iy,ix])
  tgt,conf,n=consensus(valid,deltas);tiles[k]=active_tiles(conf,tgt)
  tgt.tofile(target/(k+'-delta.f32'));conf.tofile(target/(k+'-weight.f32'));rows[k]=dict(two_views=int((n>=2).sum()),stable=int((conf>0).sum()))
 if not any(tiles.values()):return abstain(out,'no tile supports a mutually observed correction')
 meta=dict(schema=1,parent=snap,controls={k:[digest(neural/'capsule'/(k+'-'+t+'.f32')) for t in ('p','n')] for k in VIEWS},
   prior={k:digest(neural/'prior'/(k+'-albedo.png')) for k in VIEWS},priorMR={k:digest(neural/'prior'/(k+'-mr.png')) for k in VIEWS},
   guideSHA256=photos,registeredPhotos={k:digest(neural/'capsule'/(k+'.png')) for k in views},
   payload={f.name:digest(f) for f in target.glob('*.f32')},frozen_lights=digest(used_light),observedViews=sources,
   cameraRegistration=digest(cam/'registration.json'),anchors=int((~edit).sum()),sideOrientation=side,stats=rows,eligibleTiles=tiles)
 meta['physicalInputs']={f:digest(out/f) for f in ('minus.png','minus.glb','plus.png','plus.glb')}
 meta['renderSHA256']={s:{k:digest(out/s/(k+'-entera/rgba.npy')) for k in sources} for s in ('parent','minus','plus')}
 meta['raySHA256']={k:digest(cam/(k+'.f32')) for k in VIEWS}
 (target/'plan.json').write_text(json.dumps(meta,indent=2));return target

def restricted_light(light,sources,out):
 p=out/'subset-lights.json';v=json.loads(light.read_text());p.write_text(json.dumps({k:v[k] for k in sources}));return p

def receipt(receipt,path):
 """Authenticate enabled/disabled mode and the decoder's per-step tile receipt.
 The solver's private loss decrease is not evidence that the final material passes.
 """
 trace=receipt.get('physicalFeedback')
 if path is None:
  if 'physicalFeedback' in receipt:raise ValueError('unsolicited feedback')
  return True
 p=json.loads((path/'plan.json').read_text())
 steps=receipt.get('steps');allowed=p['eligibleTiles'];used=[i for i,k in enumerate(VIEWS) if allowed[k]]
 if not isinstance(trace,list) or not steps or not used:raise ValueError('missing feedback receipt')
 pairs=set();pos={};progress=False
 for row in trace:
  step,view,y,x=[row[k] for k in ('step','view','latentY','latentX')]
  if any(type(j) is not int for j in (step,view,x,y)) or step not in steps or view not in used or [y,x] not in allowed[VIEWS[view]] or (step,view) in pairs:raise ValueError('unverified step/tile')
  if view in pos and pos[view]!=(y,x):raise ValueError('feedback tile changed between steps')
  pos[view]=(y,x);pairs.add((step,view))
  before,gain,eta=[row[k] for k in ('lossBefore','lossReduction','acceptedStep')]
  if any(type(v) not in (int,float) or not np.isfinite(v) for v in (before,gain,eta)) or before<0 or gain<0 or gain>before+1e-5 or not any(abs(eta-v)<1e-7 for v in (0,.01,.02,.04)) or (eta>0)!=(gain>1e-5):raise ValueError('invalid physical update receipt')
  progress|=eta>0
 if pairs!={(s,i) for s in steps for i in used}:raise ValueError('incomplete physical feedback')
 return progress
