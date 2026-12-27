from pathlib import Path
import bpy,sys,json,numpy as np,struct,hashlib
D=Path(sys.argv[sys.argv.index('--')+1]);files=sorted(D.glob('*/native.usda'))
for file in files:
 a=file.parent.name;gold=json.loads((file.parent/'grouping-verified.json').read_text())
 bpy.ops.wm.read_factory_settings(use_empty=True)
 bpy.ops.wm.usd_import(filepath=str(file),import_materials=True)
 objs=[o for o in bpy.context.scene.objects if o.type=='MESH'];assert len(objs)==1
 m=objs[0].data;m.calc_loop_triangles()
 print(a,'faces',len(m.polygons),'quad',sum(len(p.vertices)==4 for p in m.polygons),'tri',len(m.loop_triangles),'materials',len(m.materials),'UV',len(m.uv_layers))
 assert len(m.polygons)==len(gold['faces']) and sum(len(p.vertices)==4 for p in m.polygons)==sum(len(f)==4 for f in gold['faces'])
 assert len(m.uv_layers)==1 and len(m.materials)==1
 assert all(list(p.vertices)==x for p,x in zip(m.polygons,gold['faces']))
 nodes=m.materials[0].node_tree.nodes;bs=next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
 print('linked',[(k,bs.inputs[k].is_linked) for k in ('Base Color','Roughness','Metallic')])
 for n in nodes:
  if n.type=='TEX_IMAGE':print('IMAGE',n.image.filepath,n.image.colorspace_settings.name)
 assert all(bs.inputs[k].is_linked for k in ('Base Color','Roughness','Metallic'))
 assert bs.inputs['Roughness'].links[0].from_socket.name=='Green'
 assert bs.inputs['Metallic'].links[0].from_socket.name=='Blue'
 assert bs.inputs['Base Color'].links[0].from_node.image.colorspace_settings.name=='sRGB'
 assert bs.inputs['Roughness'].links[0].from_node.inputs[0].links[0].from_node.image.colorspace_settings.name=='Non-Color'
 # strict native-source triangulation check, vertex indices preserved.
 raw=(file.parent/'shape.mesh').read_bytes();nv,nf=struct.unpack_from('<ii',raw);F=np.frombuffer(raw,dtype='<u4',offset=8+nv*24).reshape(-1,3)
 def cyclic(v):
  v=list(map(int,v));return min(tuple(v[i:]+v[:i]) for i in range(len(v)))
 actual={cyclic(t.vertices) for t in m.loop_triangles}
 expected={cyclic(f) for f in F};print('diagonal/face orientation match',len(actual&expected),'of',len(F))
 assert actual==expected and len(actual)==len(F)
 P=np.frombuffer(raw,dtype='<f4',count=nv*3,offset=8).reshape(-1,3)
 N=np.frombuffer(raw,dtype='<f4',count=nv*3,offset=8+nv*12).reshape(-1,3)
 assert np.array_equal(np.array([tuple(v.co) for v in m.vertices],dtype='f4'),P)
 rt=(file.parent/'receiver.tmesh').read_bytes();nrecv,ntri=struct.unpack_from('<ii',rt);assert ntri==nf
 uv=np.frombuffer(rt,dtype='<f4',count=nrecv*2,offset=8+24*nrecv).reshape(-1,2)
 inds=np.frombuffer(rt,dtype='<u4',offset=8+32*nrecv).reshape(-1,3)
 mismatch=0.;ndelta=0.
 lookup={cyclic(f):i for i,f in enumerate(F)}
 for tri in m.loop_triangles:
  i=lookup[cyclic(tri.vertices)]
  for vi,li in zip(tri.vertices,tri.loops):
   c=np.where(F[i]==vi)[0][0];target=uv[inds[i,c]];u,v=m.uv_layers[0].data[li].uv
   mismatch=max(mismatch,abs(float(u)-float(target[0])),abs(1-float(v)-float(target[1])))
   ndelta=max(ndelta,float(np.max(abs(np.array(m.corner_normals[li].vector)-N[vi]))))
 assert mismatch<1e-7
 print('positions exact; UV corner max',mismatch,'Blender normal encoding max delta',ndelta)
 # Check linked images are original (USD exporter didn't change files).
 for name in ('albedo','mr'):
  assert (file.parent/f'native_modelr_{name}.png').read_bytes()==(file.parent/f'{name}.png').read_bytes()
 bpy.context.preferences.filepaths.save_version=0
 bpy.ops.wm.save_as_mainfile(filepath=str(file.parent/'native-import.blend'))
