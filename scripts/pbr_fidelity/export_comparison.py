"""Create a comparison GLB by redirecting only the albedo image to a new BIN view.
Keep geometry, normals, UVs and MR bytes unchanged. Refuse external buffers or shared images."""
import argparse,json,struct
from pathlib import Path
from PIL import Image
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
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['src','png','dst']:p.add_argument(k,type=Path)
 p.add_argument('--finish',type=Path)
 export(**vars(p.parse_args()))
