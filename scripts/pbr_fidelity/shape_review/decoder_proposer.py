"""Experimental, full-mesh decoder proposal. No acceptance criterion is implied."""
from pathlib import Path
import hashlib, json, os, subprocess, sys
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'review_decoder'))
from decoder_slot import decoder_slot
from verify_proposal import VIEWS, verify


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path, shape, dtype='<f4'):
    if path.stat().st_size != int(np.prod(shape))*np.dtype(dtype).itemsize:
        raise ValueError(f'wrong array size: {path}')
    return np.memmap(path,dtype=dtype,mode='r',shape=shape)


def sample(image,y,x):
    h,w=image.shape[:2]
    y=np.clip(y,0,h-1);x=np.clip(x,0,w-1)
    i=y.astype(np.int32);j=x.astype(np.int32)
    a=(y-i).astype('f4')[...,None];b=(x-j).astype('f4')[...,None]
    ii=np.minimum(i+1,h-1);jj=np.minimum(j+1,w-1)
    return ((1-a)*((1-b)*image[i,j]+b*image[i,jj])+a*((1-b)*image[ii,j]+b*image[ii,jj]))


def guides(registered,requested,recorded):
    if registered!=recorded or set(registered)!=set(requested) or not set(VIEWS[:4])<=set(registered)<=set(VIEWS):
        raise ValueError('guide set/hash mismatch')
    return [v for v in VIEWS if v in registered]


def prepare(parent,cams,out):
    run=parent.parent
    snapshot=json.loads((parent/'snapshot.json').read_text())
    for name in ('mesh.tmesh','albedo.f32','mr.f32','albedo.png','mr.png','checkpoint.glb'):
        if digest(parent/name)!=snapshot['sha256'][name]:raise ValueError('parent mismatch: '+name)
    t=snapshot['size']; req=json.loads((run/'request.json').read_text())
    reg=json.loads((cams/'registration.json').read_text());job=json.loads((run/'run.json').read_text())
    if (reg['size']!=512 or job['resolution']!=512 or job['texture']!=t or req.get('denseMesh') is not None
        or reg['requestSHA256']!=digest(run/'request.json') or reg['meshSHA256']!=snapshot['sha256']['mesh.tmesh']
        or reg['albedoSHA256']!=snapshot['sha256']['albedo.png'] or job['seed']!=req['seed']):
        raise ValueError('camera registration or parent provenance mismatch')
    used=guides(reg['guideSHA256'],req['references'],job['guideSHA256'])
    for k in used:
        if digest(Path(req['references'][k]))!=reg['guideSHA256'][k]:raise ValueError('source photograph changed: '+k)
    out.mkdir();cap=out/'capsule';prior=out/'prior';cap.mkdir();prior.mkdir()
    maps={k:read(parent/(k+'.f32'),(t,t,3)) for k in ('albedo','mr')}
    for i,k in enumerate(VIEWS):
        native=read(cams/(k+'.f32'),(512,512,4))
        cache=read(run/f'view{i}.bin',(512,512,8))
        hit=native[:,:,3]>0
        if not (np.isfinite(cache).all() and np.isfinite(native).all() and np.array_equal(hit,cache[:,:,7]>0)):
            raise ValueError('camera/source coverage mismatch: '+k)
        if not np.allclose(native[:,:,2][hit],cache[:,:,6][hit],rtol=0,atol=2e-5):
            raise ValueError('camera/source depth mismatch: '+k)
        # Production renderControl on the visible surface: affine interpolation
        # of normalized world position and world vertex normals, white background.
        for name,val in [('n',(cache[:,:,3:6]+1)*.5),('p',.5-cache[:,:,:3]/1.15)]:
            np.where(hit[:,:,None],np.clip(val,0,1),1).astype('<f4').tofile(cap/f'{k}-{name}.f32')
        for kind,atlas in maps.items():
            rgb=sample(atlas,native[:,:,1]*t-.5,native[:,:,0]*t-.5)
            rgb=np.where(hit[:,:,None],np.clip(rgb,0,1),1)
            Image.fromarray(np.floor(rgb*255+.5).astype('u1')).save(prior/f'{k}-{kind}.png')
        if k in used:
            # alignedReference returns straight foreground RGB and a separate alpha.
            with Image.open(cams/f'{k}-ref.png') as im, Image.open(cams/f'{k}-mask.png') as mask:
                if im.size!=(512,512) or mask.size!=im.size:raise ValueError('bad guide dimensions')
                rgba=im.convert('RGBA');rgba.putalpha(mask.convert('L'));rgba.save(cap/f'{k}.png')
    doc=dict(parentSHA256=snapshot['sha256'],guideViews=used,guideSHA256=reg['guideSHA256'],
             size=t,seed=req['seed'],cameraRegistration=digest(cams/'registration.json'))
    (out/'inputs.json').write_text(json.dumps(doc,indent=2))
    return doc


def residual_atlas(parent,ids,observations,decode):
    """Transfer the diffusion-minus-VAE residual, not the codec reconstruction.
    Reuses bake's observed source coordinates/positive weights, no UV inpaint."""
    t=parent.shape[0]
    if ids.ndim!=1 or not len(ids) or ids[0]<0 or ids[-1]>=t*t or (np.diff(ids)<=0).any():
        raise ValueError('invalid surface ids')
    weighted=np.zeros((len(ids),3),'f4');total=np.zeros(len(ids),'f4')
    for obs,delta in zip(observations,decode,strict=True):
        if obs.shape!=(len(ids),3) or not np.isfinite(obs).all() or (obs[:,2]<0).any():raise ValueError('invalid bake observations')
        keep=obs[:,2]>0
        if (obs[keep,:2]<0).any() or (obs[keep,0]>delta.shape[0]-1).any() or (obs[keep,1]>delta.shape[1]-1).any():raise ValueError('out-of-frame witness')
        y,x,w=obs[keep].T
        weighted[keep]+=sample(delta,y,x)*w[:,None];total[keep]+=w
    kept=total>1e-8;result=parent.copy();flat=result.reshape(-1,3)
    flat[ids[kept]]=np.clip(flat[ids[kept]]+weighted[kept]/total[kept,None],0,1)
    return result,int(kept.sum())


def bake(parent,out,doc,n,*,freeze_anchors=False):
    run=parent.parent;t=doc['size'];decoded=out/'decoder';verify(decoded,int(doc['seed']),n)
    if json.loads((decoded/'proposal.json').read_text()).get('guideViews')!=doc['guideViews']:raise ValueError('decoder guide mismatch')
    ids=np.fromfile(run/'index.bin','<i4')
    obs=(read(run/f'obs{i}.bin',(len(ids),3)) for i in range(6))
    def deltas():
        for k in VIEWS:
            def rgb(name):
                with Image.open(decoded/f'{k}-{name}.png') as im:return np.asarray(im.convert('RGB'),dtype='f4')/255
            yield rgb('albedo')-rgb('vae-albedo')
    base=read(parent/'albedo.f32',(t,t,3))
    proposal,count=residual_atlas(base,ids,obs,deltas())
    if freeze_anchors:
        from physical_feedback import editable
        anchor=~editable(base.shape[:2]);proposal[anchor]=base[anchor]
    path=out/'proposal-albedo.f32';proposal.astype('<f4',copy=False).tofile(path)
    (out/'proposal-atlas.json').write_text(json.dumps(dict(parent=doc['parentSHA256'],proposal=digest(path),
         policy='proposal only, no automatic approval',reviewSteps=n,supported=count,
         changed=int(np.any(proposal!=base,axis=2).sum())),indent=2))
    return path


def route_options(parent,cams,out,doc,env):
    anchor=env.get('PBR_APPEARANCE_ANCHOR','front')
    if anchor not in doc['guideViews']:raise ValueError('appearance anchor must name a supplied photograph')
    flags=[] if anchor=='front' else ['--appearance-anchor',anchor]
    mode=env.get('PBR_REGISTERED_ATTENTION','0')
    if mode not in ('0','1'):raise ValueError('PBR_REGISTERED_ATTENTION must be 0 or 1')
    route=env.get('PBR_SURFACE_DINO','0')
    if route not in ('0','1') or (route=='1' and mode!='1'):raise ValueError('PBR_SURFACE_DINO requires registered attention')
    if mode=='0':return flags,anchor,None
    if route=='1':flags+=['--surface-dino']
    from plan_surface_references import run
    plan=out/'surface-reference-plan'
    run(parent,out/'capsule',cams,plan,anchor)
    return flags+['--surface-reference-plan',plan],anchor,plan

def check_route(receipt,doc,anchor,plan,surface_dino=False):
    r=json.loads(receipt.read_text())
    if r.get('appearanceAnchor','front')!=anchor or r.get('guideViews')!=doc['guideViews']:
        raise ValueError('decoder did not use requested guide set and appearance anchor')
    if surface_dino:
        from surface_dino_route import donors
        if plan is None or r.get('surfaceDinoAlbedoDonors')!=donors(plan) or r.get('surfaceDinoMRAnchor')!=anchor:
            raise ValueError('unverified appearance donors')
    elif 'surfaceDinoAlbedoDonors' in r or 'surfaceDinoMRAnchor' in r:raise ValueError('unexpected appearance donor conditioning')
    got=r.get('surfaceReferenceActiveRows')
    if plan is None:
        if got is not None:raise ValueError('unexpected registered-attention plan')
    else:
        p=json.loads((plan/'plan.json').read_text())
        if r.get('conditioningOrder')!=p['conditioningOrder']:raise ValueError('reference token order mismatch')
        expected={str(6*g*g):p['stats'][str(g)]['active'] for g in p['grids']}
        if got!=expected:raise ValueError('decoder did not apply the registered-attention plan')

def callback(parent,output):
    run=parent.parent;out=run/'decoder-material-proposal'
    if out.exists() or output.exists():raise FileExistsError('Refusing to overwrite review artifacts')
    decoder=Path(os.environ['REVIEW_DECODER']).resolve(strict=True)
    n=int(os.environ.get('REVIEW_STEPS','1'))
    if not 1<=n<=10:raise ValueError('REVIEW_STEPS must be 1..10')
    if 'REGISTERED_CAMERAS' in os.environ:cams=Path(os.environ['REGISTERED_CAMERAS'])
    else:
        cams=run/'decoder-cameras-512'
        subprocess.run([os.environ['NATIVE_REVIEW_CAMERAS'],parent,run/'request.json',cams,'512'],check=True)
    doc=prepare(parent,cams,out)
    flags,anchor,plan=route_options(parent,cams,out,doc,os.environ)
    mode=os.environ.get('PBR_PHYSICAL_FEEDBACK','0')
    if mode not in ('0','1'):raise ValueError('PBR_PHYSICAL_FEEDBACK must be 0 or 1')
    observations=None;observation_id=None
    if mode=='1':
        from physical_feedback import feedback
        observations=feedback(parent,cams,out)
        if observations is None:return
        observation_id=digest(observations/'plan.json')
        flags+=['--physical-feedback',observations]
    weights=os.environ.get('PBR_WEIGHTS',str(Path.home()/'Library/Application Support/Modelr-Multiview/models/.compat/paint-large'))
    from checkpoint_appearance import options as appearance_options, verify_mode
    appearance=os.environ.get('PBR_CHECKPOINT_APPEARANCE','0')
    flags+=appearance_options(appearance,weights,out/'capsule',doc['guideViews'])
    with decoder_slot() as slot, (out/'decoder.log').open('xb') as log:
        subprocess.run([decoder,out/'capsule',weights,out/'decoder',doc['seed'],out/'prior','--review-steps',str(n),*flags],
                       check=True,stdout=log,stderr=subprocess.STDOUT,pass_fds=(slot,))
    check_route(out/'decoder/proposal.json',doc,anchor,plan,'--surface-dino' in flags)
    manifest=json.loads((out/'decoder/proposal.json').read_text())
    verify_mode(appearance,manifest)
    if observations is not None:
        from physical_feedback import receipt
        if digest(observations/'plan.json')!=observation_id:raise ValueError('feedback plan changed during decoder run')
        progress=receipt(manifest,observations)
        (out/'physical-feedback-use.json').write_text(json.dumps(dict(planSHA256=observation_id,receiptSHA256=digest(out/'decoder/proposal.json'),acceptedUpdate=progress),indent=2))
        if not progress:
            (out/'physical-feedback-abstention.json').write_text(json.dumps({'reason':'no accepted latent update'}));return
    elif 'physicalFeedback' in manifest:raise ValueError('unexpected physical feedback')
    offer=bake(parent,out,doc,n,freeze_anchors=observations is not None)
    # No gate configured is a deliberate abstention even if the image changed.
    if gate:=os.environ.get('PBR_REGIONAL_GATE'):
        subprocess.run([gate,parent,offer,output],check=True)


if __name__=='__main__':
    if len(sys.argv)==5 and sys.argv[1]=='--prepare-only':
        prepare(*map(Path,sys.argv[2:]))
    elif len(sys.argv)==5 and sys.argv[1]=='--physical-feedback-only':
        from physical_feedback import feedback
        p,c,o=[Path(v).resolve() for v in sys.argv[2:]];prepare(p,c,o);print(feedback(p,c,o) or 'abstained')
    elif len(sys.argv)==3:callback(*map(Path,sys.argv[1:]))
    else:raise SystemExit('PARENT_DIR REVIEWED_ALBEDO | --prepare-only PARENT_DIR CAMERAS NEW_WORK')
