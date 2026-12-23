"""Generate single-photo expert weights from the current registered geometry, never RGB error.
Usage: python single_photo_experts.py JOB REGISTERED_512 NEW_PLAN_DIR
Inputs live at JOB/decoder-material-proposal/{capsule,inputs.json}. No inference."""
from pathlib import Path
import argparse,json,itertools
from observed_photos import require_distinct_photos
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from plan_surface_references import VIEWS,camera,digest,unit
from side_guide_geometry import compare_side_views
from physical_gate.measure import face_map
from physical_gate.surface_descent import owner
from physical_gate.audit_scales import same_surface
def require(ok,msg):
 if not ok:raise ValueError(msg)
def arr(p,shape):
 require(p.stat().st_size==4*int(np.prod(shape)),'bad array size: '+str(p))
 a=np.memmap(p,'<f4','r',shape=shape);require(np.isfinite(a).all(),'non-finite: '+str(p));return a
def joint(valid,quality):
 # [cells,16,photos]. Require a common patch, not two disjoint visible halves.
 selected=np.zeros_like(valid)
 for a,b in itertools.combinations(range(valid.shape[-1]),2):
  together=valid[...,a]&valid[...,b];together&=(together.sum(1)>=10)[:,None]
  selected[...,a]|=together;selected[...,b]|=together
 w=(quality*selected).sum(1);return (w/np.maximum(w.sum(1,keepdims=True),1e-12)).astype('<f4')
def weights(g,sources):
 y,x=np.meshgrid(np.arange(64)*8,np.arange(64)*8,indexing='ij')
 dy,dx=np.meshgrid([1,3,5,7],[1,3,5,7],indexing='ij');iy=y.reshape(-1,1)+dy.ravel();ix=x.reshape(-1,1)+dx.ravel()
 P=g['position'][iy,ix];N=g['normal'][iy,ix];hit=g['hit'][iy,ix];cnt=hit.sum(1)
 mean=(P*hit[...,None]).sum(1)/cnt.clip(1)[:,None];nn=unit((N*hit[...,None]).sum(1))
 local=hit&(np.linalg.norm(P-mean[:,None],axis=-1)<.032)&((N*nn[:,None]).sum(-1)>.92)&(abs(N@g['eye'])>.30)
 local&=(local.sum(1)>=12)[:,None];valid=[];qual=[]
 for s in sources:
  q=P@s['matrix'][:3]+s['matrix'][3];y,x=q[...,:2].transpose(2,0,1);a,b=np.rint(q[...,:2]).astype(int).clip(0,511).transpose(2,0,1)
  dn=(N*s['normal'][a,b]).sum(-1);z=abs(N@s['eye'])
  v=local&(y>=0)&(x>=0)&(y<=511)&(x<=511)&s['inside'][a,b]&(np.linalg.norm(P-s['position'][a,b],axis=-1)<.006)&(dn>.94)&(z>.38)
  valid.append(v);qual.append(z*z*np.maximum(0,dn))
 return joint(np.stack(valid,-1),np.stack(qual,-1)).reshape(64,64,-1)
def compatible(v,a,b):
 return (v[a][0]&v[b][0]&(np.linalg.norm(v[a][1]-v[b][1],axis=1)<.006)&((v[a][2]*v[b][2]).sum(1)>.94))
def atlas(job,views,src,W,ids,face):
 N=len(ids);obs=[arr(job/('obs%d.bin'%VIEWS.index(k)),(N,3)) for k in views];out=[]
 for start in range(0,N,65536):
  I=ids[start:start+65536];f=face.ravel()[I];v=[]
  for j,k in enumerate(views):
   s=src[k];o=obs[j][start:start+len(I)];y,x=o[:,:2].T;a,b=np.rint(o[:,:2]).astype(int).clip(0,511).T
   ok=(o[:,2]>0)&(y>=0)&(x>=0)&(y<=511)&(x<=511)&(f>=0)&(s['owner'][a,b]==f)&s['inside'][a,b]&(W[VIEWS.index(k),a//8,b//8,j]>0)
   v.append((ok,s['position'][a,b],s['normal'][a,b]))
  keep=np.zeros(len(I),bool)
  for a,b in itertools.combinations(range(len(v)),2):keep|=compatible(v,a,b)
  out.append(I[keep])
 return np.unique(np.concatenate(out)).astype('<i4')
def run(job,cams,out,*,prepared=None):
 proposal=prepared or job/'decoder-material-proposal';ip=proposal/'inputs.json';cap=proposal/'capsule';p=job/'parent';m=json.loads(ip.read_text());reg=json.loads((cams/'registration.json').read_text());req=json.loads((job/'request.json').read_text())
 gd=m['guideViews'];names=[k for k in VIEWS if k in req['references']]
 require(gd==names and set(VIEWS[:4])<=set(gd) and set(gd)==set(req['references']) and not req.get('denseMesh'),'invalid guide set or unsupported dense registration')
 mesh=digest(p/'mesh.tmesh');require(reg['meshSHA256']==mesh==m['parentSHA256']['mesh.tmesh'] and same_surface(job/'mesh.tmesh',p/'mesh.tmesh') and reg['requestSHA256']==digest(job/'request.json') and m['cameraRegistration']==digest(cams/'registration.json') and reg['size']==512,'stale geometry or registration')
 require(set(gd)==set(reg['guideSHA256']) and reg['guideSHA256']==m['guideSHA256'],'unregistered guide')
 require(len(set(m['guideSHA256'].values()))==len(gd),'duplicate source photograph is not independent support')
 require_distinct_photos(Path(req['references'][k]) for k in gd)
 face=face_map(job);geom={};src={};ctl={};registered={};raw_alpha={};render_hit={}
 for i,k in enumerate(VIEWS):
  v=arr(job/f'view{i}.bin',(512,512,8));r=arr(cams/(k+'.f32'),(512,512,4));hit=v[...,7]>0
  require(np.array_equal(hit,r[...,3]>0) and np.allclose(v[...,6][hit],r[...,2][hit],rtol=0,atol=2e-5),'stale geometry '+k)
  ctl[k]=[]
  for n,a in [('p',.5-v[...,:3]/1.15),('n',(1+v[...,3:6])*.5)]:
   file=cap/(k+'-'+n+'.f32');require(np.array_equal(arr(file,(512,512,3)),np.where(hit[...,None],a.clip(0,1),1)),'controls do not match cache: '+k);ctl[k].append(digest(file))
  mask=np.ones(hit.shape,'f');file=cap/(k+'.png');require(file.exists()==(k in gd),'missing or spurious guide '+k)
  if k in gd:
   require(digest(Path(req['references'][k]))==m['guideSHA256'][k],'source changed: '+k)
   with Image.open(file) as im:rgba=np.asarray(im.convert('RGBA'))
   with Image.open(cams/(k+'-ref.png')) as im:require(np.array_equal(rgba[...,:3],np.asarray(im.convert('RGB'))),'stale registered RGB')
   with Image.open(cams/(k+'-mask.png')) as im:require(np.array_equal(rgba[...,3],np.asarray(im.convert('L'))),'stale alpha')
   mask=rgba[...,3]/255;registered[k]=digest(file)
   if k in ['left','right']:
    with Image.open(req['references'][k]) as im:raw_alpha[k]=np.asarray(im.convert('RGBA'))[...,3]>127
    render_hit[k]=hit
  g=camera(v,mask,k);g['hit']=hit;geom[k]=g
  if k in gd:
   g['inside']&=(nd.distance_transform_edt(g['inside'])>2)&((nd.maximum_filter(v[...,6],5)-nd.minimum_filter(v[...,6],5))<.035)
   g['owner']=owner(r,face);src[k]=g
 side=compare_side_views(raw_alpha,render_hit)
 if side['status']=='contradicted':
  for k in ('left','right'):src[k]['inside'][:]=False
 W=np.stack([weights(geom[k],[src[j] for j in gd]) for k in VIEWS]);ids=np.fromfile(job/'index.bin','<i4')
 require(len(ids)>0 and ids.min()>=0 and ids.max()<face.size and len(np.unique(ids))==len(ids),'invalid receiver ids')
 I=atlas(job,gd,src,W,ids,face);out.mkdir(parents=True,exist_ok=False);W.astype('<f4').tofile(out/'weights.f32');I.tofile(out/'atlas.i32')
 doc=dict(schema=1,views=list(VIEWS),guides=gd,inputsSHA256=digest(ip),meshSHA256=mesh,guideSHA256=m['guideSHA256'],registeredSHA256=registered,controls=ctl,weightsSHA256=digest(out/'weights.f32'),atlasSHA256=digest(out/'atlas.i32'),atlasCount=len(I),activeCells=[int(x.any(-1).sum()) for x in W],sideOrientation=side['status'])
 (out/'plan.json').write_text(json.dumps(doc,indent=2));return doc
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);[ap.add_argument(k,type=Path) for k in ['job','registered','out']];a=ap.parse_args();print(json.dumps(run(a.job,a.registered,a.out),indent=2))
