"""Verify an append-only GLB comparison against the archived source and independently
specified maps. Reject other JSON edits, unchanged active image slots, external chunks."""
from pathlib import Path
import struct,json,hashlib,argparse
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
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['source','trial','color']:p.add_argument(k,type=Path)
 p.add_argument('--finish',type=Path);print(json.dumps(verify(**vars(p.parse_args())),indent=2))
