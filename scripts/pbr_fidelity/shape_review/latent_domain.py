"""One common writable UV domain for regional neural inpainting. Its only inputs
are the frozen parent and calibrated two-photo physical observations. Geometry
receivers and source camera pixels must agree about the actual surface owner.
The larger latent context is NEVER used as an atlas write mask."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from decoder_proposer import read,digest,VIEWS,sample
from physical_feedback import editable
from physical_gate.measure import face_map,actual_taps
def latent_context(aperture,geom):
 def blocks(x):return x.reshape(64,8,64,8,*x.shape[2:]).swapaxes(1,2)
 hit=geom[...,7]>0;valid=blocks(hit);n=valid.sum((2,3))
 exposed=blocks(aperture).sum((2,3));core=exposed>=1 # integrated support of at least one full registered pixel
 centers=(blocks(geom[...,:3])*valid[...,None]).sum((2,3))/n.clip(1)[...,None]
 normals=(blocks(geom[...,3:6])*valid[...,None]).sum((2,3))/n.clip(1)[...,None]
 mag=np.linalg.norm(normals,axis=2);normals/=mag.clip(.00001)[...,None]
 halo=core.copy()
 for dy,dx in [(-1,0),(1,0),(0,-1),(0,1)]:
  src=np.roll(core,(dy,dx),(0,1));keep=src&(n>=16)&(mag>.8)&(np.roll(mag,(dy,dx),(0,1))>.8)&(np.linalg.norm(centers-np.roll(centers,(dy,dx),(0,1)),axis=2)<.04)&((normals*np.roll(normals,(dy,dx),(0,1))).sum(2)>.93)
  if dy==1:keep[0]=False
  if dy==-1:keep[-1]=False
  if dx==1:keep[:,0]=False
  if dx==-1:keep[:,-1]=False
  halo|=keep
 return (core.astype('f4')+.5*(halo&~core)).astype('<f4')
def prepare(job,neural,cams,physical,out):
 out.mkdir();p=json.loads((physical/'plan.json').read_text());m=json.loads((neural/'inputs.json').read_text());parent=job/'parent';snap=json.loads((parent/'snapshot.json').read_text())
 assert p['parent']==snap['sha256']==m['parentSHA256'] and p['guideSHA256']==m['guideSHA256'] and digest(cams/'registration.json')==m['cameraRegistration']
 assert all(digest(parent/f)==s for f,s in p['parent'].items())
 assert all(digest(physical/f)==s for f,s in p['payload'].items())
 t=snap['size'];ids=np.fromfile(job/'index.bin','<i4');assert (np.diff(ids)>0).all() and len(ids)>0;N=len(ids)
 positions,normals=[read(job/f,(N,3)) for f in ('pos.bin','nrm.bin')];face=face_map(job);owner=face.ravel()[ids];permitted=editable((t,t)).ravel()[ids]&(owner>=0)
 votes=np.zeros(N,'B');lo=np.full((N,3),np.inf,'f');hi=-lo.copy()
 geometry={};rays={}
 for i,k in enumerate(VIEWS):
  assert digest(cams/(k+'.f32'))==p['raySHA256'][k];ray=rays[k]=read(cams/(k+'.f32'),(512,512,4));v=geometry[k]=read(job/f'view{i}.bin',(512,512,8))
  assert np.array_equal(ray[...,3]>0,v[...,7]>0) and np.allclose(v[...,6],ray[...,2],rtol=0,atol=2e-5)
  assert [digest(neural/'capsule'/(k+'-'+s+'.f32')) for s in ('p','n')]==p['controls'][k]
  assert all(digest(neural/'prior'/(k+'-'+s+'.png'))==p[key][k] for s,key in [('albedo','prior'),('mr','priorMR')])
  if k not in p['observedViews']:continue
  weight=read(physical/(k+'-weight.f32'),(512,512));delta=read(physical/(k+'-delta.f32'),(512,512,3));obs=read(job/f'obs{i}.bin',(N,3))
  ii,ww=actual_taps(ray[...,:2].reshape(-1,2),(t,t));own=face.ravel()[ii];main=own[np.arange(len(ii)),ww.argmax(1)];safe=np.where(((own==main[:,None])*ww).sum(1)>.98,main,-1).reshape(512,512)
  for sl in np.array_split(np.flatnonzero(permitted&(obs[:,2]>0)),16):
   y,x=obs[sl,:2].T;iy,ix=np.rint(y).astype(int).clip(0,511),np.rint(x).astype(int).clip(0,511)
   ok=(y>=0)&(y<=511)&(x>=0)&(x<=511)&(weight[iy,ix]>0)&(safe[iy,ix]==owner[sl])&(np.linalg.norm(v[iy,ix,:3]-positions[sl],axis=1)<.006)&((v[iy,ix,3:6]*normals[sl]).sum(1)>.93)
   keep=sl[ok];color=delta[iy[ok],ix[ok]];votes[keep]+=1;lo[keep]=np.minimum(lo[keep],color);hi[keep]=np.maximum(hi[keep],color)
 # One such receiver already binds TWO source photos. Other agreeing projections
 # can confirm, never override a sign conflict in a material correction.
 use=(votes>0)&((hi-lo).max(1)<8/255);mask=np.zeros(t*t,bool);mask[ids[use]]=True
 if not mask.any():raise ValueError('no jointly observed writable texels')
 atlas=np.flatnonzero(mask).astype('<i4');atlas.tofile(out/'atlas.i32');stats={}
 for k in VIEWS:
  r=rays[k];ii,ww=actual_taps(r[...,:2].reshape(-1,2),(t,t));ap=(mask[ii]*ww).sum(1).reshape(512,512)*(r[...,3]>0)
  cm=latent_context(ap,geometry[k]);cm.tofile(out/(k+'.f32'));stats[k]=dict(core=int((cm==1).sum()),context=int((cm==.5).sum()))
 if not any(row['core'] for row in stats.values()):raise ValueError('no measurable latent support')
 f=list(out.glob('*.f32'))+[out/'atlas.i32']
 (out/'plan.json').write_text(json.dumps(dict(schema=1,parent=p['parent'],controls=p['controls'],prior=p['prior'],priorMR=p['priorMR'],registeredPhotos=p['registeredPhotos'],guideSHA256=p['guideSHA256'],physicalPlan=digest(physical/'plan.json'),inputs=digest(neural/'inputs.json'),payload={q.name:digest(q) for q in f},stats=stats,writable=len(atlas),size=t,source='strict geometry-matched recipients of >=2-source physical agreement'),indent=2));return stats
if __name__=='__main__':
 import sys
 print(prepare(*[Path(s).resolve() for s in sys.argv[1:]]))
