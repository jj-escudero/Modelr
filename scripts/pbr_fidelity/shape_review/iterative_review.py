"""Chain *approved* material checkpoints, not raw decoder offers. CPU coordinator."""
from pathlib import Path
import hashlib, json, os, shutil, struct, subprocess, sys
import numpy as np
from PIL import Image

FILES=('mesh.tmesh','albedo.f32','mr.f32','albedo.png','mr.png','checkpoint.glb')
CACHE=('run.json','request.json','mesh.tmesh','index.bin','pos.bin','nrm.bin','coverage.bin',
       *(f'{tag}{i}.bin' for i in range(6) for tag in ('obs','view')))
GATE_DIR='revision-ia-regional'


def doc(path):return json.loads(path.read_text())
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,obj):
    with path.open('x') as f:json.dump(obj,f,indent=2)
def rgb(path):
    with Image.open(path) as im:
        if im.convert('RGBA').getchannel('A').getextrema()!=(255,255):raise ValueError('nonopaque material texture')
        return np.array(im.convert('RGB'))
def snapshot(parent):
    d=doc(parent/'snapshot.json')
    if set(d['sha256'])!=set(FILES) or any(sha(parent/k)!=d['sha256'][k] for k in FILES):
        raise ValueError('snapshot checksum mismatch')
    return d


def glb(path):
    raw=path.read_bytes()
    if struct.unpack_from('<4sII',raw)!=(b'glTF',2,len(raw)):raise ValueError('unsupported GLB')
    n,kind=struct.unpack_from('<I4s',raw,12);m,bin_kind=struct.unpack_from('<I4s',raw,20+n)
    if kind!=b'JSON' or bin_kind!=b'BIN\0' or len(raw)!=28+n+m:raise ValueError('invalid GLB chunks')
    return json.loads(raw[20:20+n]),raw[28+n:]


def verify_gated_glb(parent,child,png):
    # The existing physical gate appends a PNG bufferView to the immutable GLB.
    # Require exactly this operation, including identical nodes/material factors,
    # UV/normal/index bytes, MR image data, and sampler configuration.
    a,old=glb(parent); b,new=glb(child)
    def image_index(j):
        mats=j['materials']
        if len(mats)!=1:raise ValueError('expected one Modelr PBR material')
        tx=mats[0]['pbrMetallicRoughness']['baseColorTexture']['index']
        return j['textures'][tx]['source']
    i=image_index(a)
    if image_index(b)!=i or len(a['buffers'])!=1 or len(b['buffers'])!=1:raise ValueError('material/buffer mismatch')
    old_views=a['bufferViews'];new_views=b['bufferViews']
    if (new_views[:-1]!=old_views or b['images'][i]['bufferView']!=len(old_views)
        or not new.startswith(old)):raise ValueError('non-albedo geometry/buffer modification')
    v=new_views[-1];begin=v.get('byteOffset',0);length=v['byteLength']
    if v['buffer']!=0 or begin<len(old) or new[begin:begin+length]!=png.read_bytes():raise ValueError('wrong embedded albedo')
    b['images'][i]['bufferView']=a['images'][i]['bufferView']
    b['bufferViews']=old_views; b['buffers'][0]['byteLength']=a['buffers'][0]['byteLength']
    if a!=b:raise ValueError('non-albedo scene modification')


from physical_gate.policy import qualifies

def promote(parent,job,approved,dest):
    """No new policy: authenticate the existing gate's decision/material; fail closed."""
    d=snapshot(parent);gate=job/GATE_DIR
    decision=doc(gate/'decision.json')
    if decision.get('estado')!='aplicar_solo_albedo':return False
    candidate=gate/'compuesto.glb';png=gate/'compuesto.png'
    if (decision.get('padre')!=d['sha256']['checkpoint.glb'] or decision.get('candidato')!=sha(candidate)
        or not qualifies(doc(gate/'fisico.json'),doc(job/'request.json')['references'])):raise ValueError('missing/mismatched physical evidence')
    verify_gated_glb(parent/'checkpoint.glb',candidate,png)
    size=d['size'];shape=(size,size,3)
    if (approved.is_symlink() or not approved.is_file() or approved.stat().st_size!=size*size*12):
        raise ValueError('invalid float atlas')
    f=np.memmap(approved,'<f4','r',shape=shape);old=np.memmap(parent/'albedo.f32','<f4','r',shape=shape)
    if not np.isfinite(f).all() or f.min()<0 or f.max()>1:raise ValueError('invalid RGB values')
    quant=np.floor(f*255+.5).astype('u1')
    if not np.array_equal(quant,rgb(png)):raise ValueError('float atlas differs from rendered compound')
    changed=np.any(quant!=rgb(parent/'albedo.png'),axis=-1);count=int(changed.sum())
    if not count:return False
    if decision.get('texeles')!=count or not np.array_equal(f[~changed],old[~changed]):
        raise ValueError('changed-texel/untouched-float mismatch')
    dest.mkdir()
    for name in FILES:
        src={'albedo.f32':approved,'albedo.png':png,'checkpoint.glb':candidate}.get(name,parent/name)
        shutil.copyfile(src,dest/name)
    write(dest/'snapshot.json',{**d,'sha256':{k:sha(dest/k) for k in FILES}})
    return True


def final_reserve(parent,current,root):
    """One audit AFTER the last adjustment; no tuning, retries or partial
    promotion if any reserved view vetoes the frozen, cumulative material."""
    from physical_gate.glb import export,verify
    from physical_gate.audit_scales import run
    from physical_gate.disjoint import supported
    final=root/'final-reserve';final.mkdir()
    before=snapshot(parent);frozen=snapshot(current);png=current/'albedo.png'
    for k in ('mesh.tmesh','mr.png','mr.f32'):
        if before['sha256'][k]!=frozen['sha256'][k]:raise ValueError('final material changed a protected stream')
    light=root/'round-01'/GATE_DIR/'calibracion/luces.json';lhash=sha(light)
    refs=doc(parent.parent/'request.json')['references'];guides={k:sha(Path(v)) for k,v in refs.items()}
    # A chain can contain unused intermediate texture views. Modelr itself
    # returns only the final RGB atlas on the original geometry/MR.
    glb=final/'frozen.glb';export(parent/'checkpoint.glb',png,glb);verify(parent/'checkpoint.glb',glb,png)
    candidate=sha(glb);run(parent,glb,png,light,final/'audit')
    receipt=doc(final/'audit/audit.json')
    if (snapshot(parent)!=before or snapshot(current)!=frozen or sha(light)!=lhash or sha(glb)!=candidate or
        receipt.get('guideSHA256')!=guides or (receipt.get('parent'),receipt.get('candidate'),receipt.get('lights'))!=(before['sha256']['checkpoint.glb'],candidate,lhash)):
        raise ValueError('reserved comparison did not bind the frozen material')
    return supported(receipt,refs)

def chain(parent,output,rounds,invoke,*,cache=CACHE,reserve=final_reserve):
    if not callable(reserve):raise ValueError("a final reserve is required for every profile")
    if not 1<=rounds<=8:raise ValueError('rounds must be in 1..8')
    if output.exists() or output.is_symlink():raise FileExistsError(output)
    root=parent.parent/'iterative-decoder-review';root.mkdir()
    original=snapshot(parent);current=parent;rows=[]
    for i in range(1,rounds+1):
        job=root/f'round-{i:02}';job.mkdir();p=job/'parent'
        # No writes or hardlinks back into the real run or a prior accepted parent.
        for k in cache:shutil.copyfile(parent.parent/k,job/k)
        shutil.copytree(current,p)
        row={'round':i,'parent':snapshot(p)['sha256']['checkpoint.glb']}; rows.append(row)
        try:
            approved=job/'reviewed-albedo.f32';invoke(p,approved)
            if snapshot(p)!=snapshot(current):raise ValueError('reviewer changed its input')
            if not approved.exists():
                row['result']='abstained';break
            accepted=job/'accepted'
            if not promote(p,job,approved,accepted):row['result']='no-approved-visible-change';break
            current=accepted
            row.update(result='approved',checkpoint=snapshot(current)['sha256']['checkpoint.glb'])
        except (OSError,ValueError,KeyError,TypeError,IndexError,struct.error,subprocess.CalledProcessError) as e:
            row.update(result='unverified; retained last approval',error=str(e));break
    last=snapshot(current)
    meta={'schema':1,'initial':original['sha256'],'rounds':rows}
    if last['sha256']['albedo.f32']!=original['sha256']['albedo.f32']:
        audit={'provisional':last['sha256'],'approved':False};meta['finalReserve']=audit
        try:audit['approved']=reserve(parent,current,root) is True
        except (OSError,ValueError,TypeError,KeyError,IndexError,AssertionError,struct.error,subprocess.CalledProcessError) as e:
            audit['error']=str(e)
        if not audit['approved']:current=parent;last=original
    meta['final']=last['sha256'];write(root/'chain.json',meta)
    if last['sha256']['albedo.f32']!=original['sha256']['albedo.f32']:
        with (current/'albedo.f32').open('rb') as a, output.open('xb') as b:shutil.copyfileobj(a,b)
    return rows


if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('iterative-review PARENT_DIR FINAL_OUTPUT_F32')
    p,out=map(Path,sys.argv[1:])
    if not os.environ.get('PBR_REGIONAL_GATE'):
        print('No PBR_REGIONAL_GATE configured; abstaining without generating a proposal.',file=sys.stderr)
        raise SystemExit(0)
    proposer=Path(__file__).with_name('decoder-proposer')
    def invoke(parent,output):
        env=os.environ.copy()
        # A previous camera bank is keyed by the exact parent PNG. Re-register.
        env.pop('REGISTERED_CAMERAS',None)
        subprocess.run([proposer,parent,output],env=env,check=True)
    if os.environ.get('PBR_FINAL_RESERVE','1')!='1':
        raise ValueError('native publication cannot disable the independent final reserve')
    chain(p,out,int(os.environ.get('PBR_REVIEW_ROUNDS','2')),invoke)
