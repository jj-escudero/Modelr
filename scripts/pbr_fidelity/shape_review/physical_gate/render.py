"""Blender-only entry point: MODE GLB JOB REGISTERED_CAMERAS NEW_DIR SIZE VIEWS [LIGHTS].
Camera transform is fitted from the job's actual 512-pixel Paint control fragments.
Output sampling resolution changes, not frustum size or normalized world positions.
"""
from pathlib import Path
import sys,json
import numpy as np

LAMP_DIRECTIONS=(('frontal',0,0,1),('arriba',0,1,.65),('izquierda',-1,.45,.75),
                 ('derecha',1,.45,.75),('inferior',0,-1,.45),('contraluz',-.4,.4,-1))
VIEWS=('front','left','back','right','top','bottom')


def capture_width_units(registration, size):
    """Blender spans n pixel *edges*, SwiftRaster maps NDC to n-1 centers.
    The input camera fit is in 512-center coordinates. Keep old unmarked
    registrations replayable against their original parent renders."""
    if registration['size'] != size or size < 2:
        raise ValueError('Camera registration size does not match the render')
    if 'rasterConvention' not in registration:
        return 512.0
    if registration['rasterConvention'] != 'swift-raster-endpoints-v1':
        raise ValueError('Unsupported native raster convention')
    return size * 511.0 / (size - 1)


def validate_sampling(profile):
    if (not isinstance(profile,dict) or set(profile)!={'samples','seed','adaptive'} or
        type(profile['samples'])!=int or not 1<=profile['samples']<=4096 or
        type(profile['seed'])!=int or not 0<=profile['seed']<=2**31-1 or
        type(profile['adaptive'])!=bool):
        raise ValueError('Invalid diagnostic Cycles sampling profile')

def render(mode,src,job,cameras,out,size,requested,lightfile=None,*,sampling_profile=None):
    import bpy
    from mathutils import Vector, Matrix
    if mode not in ('bases','material','footprint') or (mode=='bases')!=(lightfile is None):
        raise ValueError('Specify lights only for a material render')
    if size not in (512,768,1024,1280,1536) or mode=='bases' and size!=512:raise ValueError('Unsupported gate resolution')
    if not requested or len(set(requested))!=len(requested) or not set(requested)<=set(VIEWS):raise ValueError('Invalid camera keys')
    coeff=json.loads(lightfile.read_text()) if mode=='material' else None
    capture_width=capture_width_units(json.loads((cameras/'registration.json').read_text()),size)
    out.mkdir()
    raw=np.fromfile(job/'mesh.tmesh','<u4');pg=raw[2:2+3*int(raw[0])].view('f').reshape(-1,3)
    p=pg[:,[0,2,1]]*[-1,1,-1];ctr=(p.max(0)+p.min(0))/2;sc=.575/np.linalg.norm(p-ctr,axis=1).max()
    bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=str(src.resolve()))
    s=bpy.context.scene
    s.render.engine='CYCLES';s.cycles.samples=6 if mode=='bases' else 24
    s.cycles.seed=11;s.cycles.use_denoising=False;s.cycles.max_bounces=2
    if sampling_profile is not None:
        # Standalone sampling-reproducibility diagnostic. The standard CLI and
        # its fitter do not take overrides; never reuse an old parent here.
        if mode not in ('bases','material'):raise ValueError('Sampling study needs physical lighting')
        validate_sampling(sampling_profile)
        s.cycles.samples=sampling_profile['samples'];s.cycles.seed=sampling_profile['seed']
        s.cycles.use_adaptive_sampling=sampling_profile['adaptive']
        (out/'sampling.json').write_text(json.dumps(dict(samples=s.cycles.samples,seed=s.cycles.seed,
            adaptive=s.cycles.use_adaptive_sampling,device=s.cycles.device,blender=bpy.app.version_string)))

    s.render.resolution_x=s.render.resolution_y=size;s.render.resolution_percentage=100
    s.render.image_settings.file_format='OPEN_EXR';s.render.image_settings.color_depth='32';s.render.film_transparent=True
    world=bpy.data.worlds.new('Ambiente');world.use_nodes=True;s.world=world
    bg=world.node_tree.nodes.get('Background');bg.inputs[0].default_value=(1,1,1,1)
    camera=bpy.data.cameras.new('Camara');cam=bpy.data.objects.new('Camara',camera)
    s.collection.objects.link(cam);s.camera=cam;camera.type='ORTHO'
    light=bpy.data.lights.new('Sol','SUN');lamp=bpy.data.objects.new('Sol',light)
    s.collection.objects.link(lamp);light.angle=.17
    if mode=='footprint':
        # The same texture node, UV link, extension, interpolation, camera and AA.
        # Each emission channel is an independent indicator, no winner-take-all
        # on a mixed fragment. Never use these masks as replacement albedo.
        arr=np.load(lightfile,allow_pickle=False)
        if arr.shape!=(2048,2048,3) or arr.dtype!=np.float32 or not np.isfinite(arr).all() or arr.min()<0 or arr.max()>1:raise ValueError('invalid support atlas')
        h,w=arr.shape[:2];im=bpy.data.images.new('Support',width=w,height=h,alpha=True,float_buffer=True)
        im.colorspace_settings.name='Non-Color';im.alpha_mode='STRAIGHT';rgba0=np.ones((h,w,4),'f');rgba0[...,:3]=arr[::-1];im.pixels.foreach_set(rgba0.ravel());im.update()
        for m in {m for obj in s.objects if obj.type=='MESH' for m in obj.data.materials}:
            nt=m.node_tree;bs=next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED');tex=bs.inputs['Base Color'].links[0].from_node
            if tex.type!='TEX_IMAGE':raise ValueError('not a native albedo texture node')
            tex.image=im;em=nt.nodes.new('ShaderNodeEmission');nt.links.new(tex.outputs['Color'],em.inputs['Color'])
            nt.links.new(em.outputs[0],next(n for n in nt.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output).inputs['Surface'])
        bg.inputs[1].default_value=0;light.energy=0
    stats={}
    for idx,key in enumerate(VIEWS):
        if key not in requested:continue
        v=np.fromfile(job/f'view{idx}.bin','f').reshape(512,512,8)
        Y,X=np.where(v[:,:,7]>0);y,x=Y[::21],X[::21]
        M=np.linalg.lstsq(np.c_[v[y,x,:3],np.ones(len(y))],np.c_[x,y,v[y,x,6]],rcond=None)[0]
        right=Vector(-M[:3,0]).normalized();up=Vector(M[:3,1]).normalized();eye=Vector(-M[:3,2]).normalized()
        flip=right.cross(up).dot(eye)<0;stats[key]={}
        center0=np.linalg.lstsq(M[:3,:2].T,np.array([255.5,255.5])-M[3,:2],rcond=None)[0]
        center=Vector(-center0/sc-ctr)
        camera.ortho_scale=capture_width/float(np.linalg.norm(M[:3,0]))/sc
        mat=Matrix([(-right if flip else right),up,eye]).transposed().to_4x4()
        mat.translation=center+eye*3;cam.matrix_world=mat
        mask=(v[:,:,7]>0 if size==512 else np.memmap(cameras/(key+'.f32'),'f','r').reshape(size,size,4)[...,3]>0)
        dest=out/(key+'-entera');dest.mkdir()
        def rgba():
            file=dest/'temporal.exr';s.render.filepath=str(file.resolve());bpy.ops.render.render(write_still=True)
            im=bpy.data.images.load(str(file.resolve()),check_existing=False)
            buf=np.empty(size*size*4,'f');im.pixels.foreach_get(buf);a=buf.reshape(size,size,4)[::-1]
            if flip:a=a[:,::-1]
            bpy.data.images.remove(im);file.unlink()
            hit=a[...,3]>.5;overlap=float((hit&mask).sum()/(hit|mask).sum())
            if not overlap>.978:raise ValueError(f'Camera registration mismatch: {key}: {overlap}')
            stats[key]['entera']=overlap
            return a
        if mode=='footprint':
            np.save(dest/'rgba.npy',rgba().astype('f4'))
        elif mode=='bases':
            for name,xx,yy,zz in (('ambiente',0,0,1),*LAMP_DIRECTIONS):
                bg.inputs[1].default_value=1 if name=='ambiente' else 0
                light.energy=0 if name=='ambiente' else 1
                lamp.rotation_euler=(-(right*xx+up*yy+eye*zz)).to_track_quat('-Z','Y').to_euler()
                a=rgba()
                if name=='ambiente':np.save(dest/'alpha.npy',a[...,3].astype('f2'))
                np.save(dest/(name+'.npy'),a[:,:,:3].astype('f2'))
        else:
            # Optional, explicit per-lamp linear RGB for isolated photometry;
            # ordinary lamp receipts remain white with the original intensities.
            colors=coeff[key].get('colorLineal')
            if colors is not None:
                if set(colors)!=set(('ambiente',*(v[0] for v in LAMP_DIRECTIONS))) or any(np.shape(c)!=(3,) or not np.isfinite(c).all() or np.min(c)<0 or np.max(c)>1 for c in colors.values()):raise ValueError('Invalid incident lamp color')
            bg.inputs[0].default_value=(*colors['ambiente'],1) if colors is not None else (1,1,1,1)
            bg.inputs[1].default_value=coeff[key]['luces']['ambiente'];light.energy=0;temporary=[]
            for name,xx,yy,zz in LAMP_DIRECTIONS:
                l=bpy.data.lights.new(name,'SUN');ob=bpy.data.objects.new(name,l);s.collection.objects.link(ob)
                l.angle=.17;l.energy=coeff[key]['luces'][name]
                if colors is not None:l.color=colors[name]
                ob.rotation_euler=(-(right*xx+up*yy+eye*zz)).to_track_quat('-Z','Y').to_euler()
                temporary.append(ob)
            np.save(dest/'rgba.npy',rgba().astype('f2'))
            for ob in temporary:bpy.data.objects.remove(ob,do_unlink=True)
    (out/'camaras.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:]
    if len(args) not in (7,8):raise SystemExit(__doc__)
    render(args[0],*(Path(x) for x in args[1:5]),int(args[5]),args[6].split(','),
           Path(args[7]) if len(args)==8 else None)
