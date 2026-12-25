"""Read-only render of a Modelr GLB using STEP 2B's fixed camera/lighting recipe.
Usage: Blender -b -t 6 -P render_trellis_review.py -- model.glb output-directory
No GLB is changed. Renders use the same normalized bound frame as the benchmark.
"""
import bpy, math, sys
from mathutils import Vector
from pathlib import Path
def aim(obj,target): obj.rotation_euler=(Vector(target)-obj.location).to_track_quat('-Z','Y').to_euler()
def setup():
 s=bpy.context.scene; s.render.engine='CYCLES'; s.cycles.device='CPU'; s.cycles.samples=16; s.cycles.use_denoising=True; s.render.resolution_x=512; s.render.resolution_y=512; s.render.resolution_percentage=100; s.render.film_transparent=True; s.view_settings.view_transform='Standard'; s.view_settings.look='None'; s.view_settings.exposure=0; s.view_settings.gamma=1
 s.world=bpy.data.worlds.new('Neutral') if not s.world else s.world; s.world.use_nodes=True; s.world.node_tree.nodes.get('Background').inputs[0].default_value=(.5,.5,.5,1); s.world.node_tree.nodes.get('Background').inputs[1].default_value=.45
 def light(name,pos,power,size):
  d=bpy.data.lights.new(name,'AREA'); d.energy=power; d.shape='DISK'; d.size=size; ob=bpy.data.objects.new(name,d); s.collection.objects.link(ob); ob.location=pos; aim(ob,(0,0,0))
 light('Key',(-2,-3,3),180,3); light('Fill',(2,-1,1.5),100,3); light('Rim',(1,2,2),160,2)
 camd=bpy.data.cameras.new('Fixed ortho'); camd.type='ORTHO'; camd.ortho_scale=1.15; cam=bpy.data.objects.new('Fixed ortho',camd); s.collection.objects.link(cam); s.camera=cam
 return s,cam

path, dest = map(Path, sys.argv[sys.argv.index('--')+1:])
dest.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(path.resolve()))
obs=[ob for ob in bpy.context.scene.objects if ob.type=='MESH']
coords=[ob.matrix_world@Vector(c) for ob in obs for c in ob.bound_box]
lo=Vector(tuple(min(v[i] for v in coords) for i in range(3)))
hi=Vector(tuple(max(v[i] for v in coords) for i in range(3)))
cen=(lo+hi)/2
scale=1/max(hi-lo)
for ob in obs:
    ob.location=(ob.location-cen)*scale; ob.scale*=scale
s,cam=setup()
def shot(mode,view,az,el=0,z=0,zoom=1.15):
    a=math.radians(az); e=math.radians(el)
    cam.location=(3*math.sin(a)*math.cos(e),-3*math.cos(a)*math.cos(e),z+3*math.sin(e))
    if abs(el)==90:
        cam.rotation_euler=(0,0,(0 if el>0 else math.pi)) if el>0 else (math.pi,0,math.pi)
    else: aim(cam,(0,0,z))
    cam.data.ortho_scale=zoom
    s.render.filepath=str((dest/f'{mode}-{view}.png').resolve())
    bpy.ops.render.render(write_still=True)
for mode in ('pbr','albedo'):
    if mode=='albedo':
        for mat in bpy.data.materials:
            if not mat.use_nodes: continue
            nt=mat.node_tree
            bs=next((x for x in nt.nodes if x.type=='BSDF_PRINCIPLED'),None)
            oo=next((x for x in nt.nodes if x.type=='OUTPUT_MATERIAL'),None)
            if bs is None or oo is None: continue
            em=nt.nodes.new('ShaderNodeEmission'); inp=bs.inputs['Base Color']
            if inp.is_linked: nt.links.new(inp.links[0].from_socket,em.inputs['Color'])
            else: em.inputs['Color'].default_value=inp.default_value
            nt.links.new(em.outputs[0],oo.inputs['Surface'])
    for view,az in {'front':0,'left':90,'back':180,'right':270,'oblique':35}.items():
        shot(mode,view,az,7 if view=='oblique' else 0)
    shot(mode,'top',0,90); shot(mode,'bottom',0,-90)
