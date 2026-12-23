"""Append and verify a single replacement base-color PNG; keep existing GLB payloads."""
from pathlib import Path
from PIL import Image
import hashlib,json,struct
def export(src,png,dst,finish=None):
 raw=src.read_bytes()
 magic,vers,total=struct.unpack_from('<4sII',raw)
 assert magic==b'glTF' and vers==2 and total==len(raw)
 nj,typ=struct.unpack_from('<II',raw,12);assert typ==0x4e4f534a
 doc=json.loads(raw[20:20+nj])
 nb,typ=struct.unpack_from('<II',raw,20+nj);assert typ==0x004e4942
 buf=raw[28+nj:];assert len(buf)==nb and len(doc['buffers'])==1 and 'uri' not in doc['buffers'][0]
 pbr=doc['materials'][0]['pbrMetallicRoughness'];images=doc['images'];ts=doc['textures']
 alb=ts[pbr['baseColorTexture']['index']]['source'];mr=ts[pbr['metallicRoughnessTexture']['index']]['source'];assert alb!=mr
 # Append only; old geometry/UVs and original bytes never move.
 for image_path,image_id in [(png,alb)]+([(finish,mr)] if finish else []):
  texture=image_path.read_bytes()
  with Image.open(image_path) as im:assert im.format=='PNG' and im.size==(2048,2048)
  buf+=b'\0'*(-len(buf)%4)
  doc['bufferViews'].append({'buffer':0,'byteOffset':len(buf),'byteLength':len(texture)})
  images[image_id].update(bufferView=len(doc['bufferViews'])-1,mimeType='image/png')
  buf+=texture
 doc['buffers'][0]['byteLength']=len(buf);buf+=b'\0'*(-len(buf)%4)
 js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*(-len(js)%4)
 with dst.open('xb') as f:f.write(struct.pack('<4sIIII',b'glTF',2,28+len(js)+len(buf),len(js),0x4e4f534a)+js+struct.pack('<II',len(buf),0x004e4942)+buf)
def read(p):
 raw=p.read_bytes()
 if len(raw)<28 or struct.unpack_from('<4sII',raw)!=(b'glTF',2,len(raw)):raise ValueError('invalid GLB')
 n,t=struct.unpack_from('<II',raw,12);bn,bt=struct.unpack_from('<II',raw,20+n)
 if t!=0x4e4f534a or bt!=0x004e4942 or 28+n+bn!=len(raw):raise ValueError('expected JSON and BIN only')
 return json.loads(raw[20:20+n]),raw[28+n:]

def verify(source,trial,color,finish=None):
 a,u=read(source);b,v=read(trial);image=b['images'];views=b['bufferViews']
 if not v.startswith(u):raise ValueError('original binary bytes modified')
 pbr=a['materials'][0]['pbrMetallicRoughness'];sha={};updates=[('baseColorTexture',color)]+([('metallicRoughnessTexture',finish)] if finish else [])
 for k,p in updates:
  img=b['textures'][pbr[k]['index']]['source'];i=image[img]['bufferView'];bv=views[i];start=bv.get('byteOffset',0);data=v[start:start+bv['byteLength']]
  if i<len(a['bufferViews']) or bv['buffer']!=0 or start<len(u) or image[img]['mimeType']!='image/png' or data!=p.read_bytes():raise ValueError(k+' active map mismatch')
  sha[k]=hashlib.sha256(data).hexdigest();image[img]=a['images'][img]
 if len(views)!=len(a['bufferViews'])+len(updates):raise ValueError('unexpected view count')
 b['bufferViews']=views[:len(a['bufferViews'])]
 if len(b['buffers'])!=1 or not 0<=len(v)-b['buffers'][0]['byteLength']<=3:raise ValueError('invalid BIN length')
 b['buffers'][0]['byteLength']=a['buffers'][0]['byteLength']
 if a!=b:raise ValueError('unapproved material, geometry or scene change')
 return sha

def verify_native_repack(source,trial,png):
 """Modelr may repack the entire BIN on native export. Require unchanged scene,
 semantics, accessors, samplers and bytes for every non-albedo buffer view."""
 a,u=read(source);b,v=read(trial)
 for d,buf in ((a,u),(b,v)):
  if len(d['buffers'])!=1 or 'uri' in d['buffers'][0] or not 0<=len(buf)-d['buffers'][0]['byteLength']<=3:raise ValueError('external or invalid native buffer')
 if len(a['materials'])!=1 or a['images']!=b['images']:raise ValueError('unexpected Modelr image structure')
 m=a['materials'][0]['pbrMetallicRoughness'];idx=lambda key:a['images'][a['textures'][m[key]['index']]['source']]['bufferView']
 image=idx('baseColorTexture')
 if image==idx('metallicRoughnessTexture') or any(t.get('bufferView')==image for t in a['accessors']):raise ValueError('shared base-color buffer view')
 av,bv=a['bufferViews'],b['bufferViews']
 if len(av)!=len(bv):raise ValueError('native buffer view count mismatch')
 for i,(before,after) in enumerate(zip(av,bv)):
  slices=[]
  for view,doc,buf in ((before,a,u),(after,b,v)):
   start=view.pop('byteOffset',0);length=view['byteLength']
   if view['buffer']!=0 or start<0 or length<1 or start+length>doc['buffers'][0]['byteLength']:raise ValueError('invalid native range')
   slices.append(buf[start:start+length])
  if i==image:
   if slices[1]!=png.read_bytes():raise ValueError('native albedo payload mismatch')
   before.pop('byteLength');after.pop('byteLength')
  elif slices[0]!=slices[1]:raise ValueError('non-albedo payload changed')
 a['buffers'][0].pop('byteLength');b['buffers'][0].pop('byteLength')
 if a!=b:raise ValueError('native geometry, materials or scene changed')
