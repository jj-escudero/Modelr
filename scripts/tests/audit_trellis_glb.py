#!/usr/bin/env python3
"""Read-only local regression audit. Optional Pillow/numpy are test-only, never app deps."""
import argparse, io, json, hashlib, struct
from pathlib import Path
import numpy as np
from PIL import Image

def parse(path):
    raw=Path(path).read_bytes()
    magic, version, size=struct.unpack_from('<4sII',raw)
    assert (magic,version,size)==(b'glTF',2,len(raw))
    js,typ=struct.unpack_from('<II',raw,12); assert typ==0x4e4f534a
    j=json.loads(raw[20:20+js]); bn,typ=struct.unpack_from('<II',raw,20+js);assert typ==0x004e4942
    b=raw[28+js:28+js+bn]
    return j,b

def view(j,b,i):
    v=j['bufferViews'][i]; off=v.get('byteOffset',0)
    return b[off:off+v['byteLength']]

def inspect(path):
    j,b=parse(path)
    p=j['meshes'][0]['primitives'][0]; a=p['attributes'] | {'INDICES':p['indices']}
    attributes={}
    for key in ['POSITION','NORMAL','TEXCOORD_0','INDICES']:
        acc=j['accessors'][a[key]]
        assert acc.get('byteOffset',0)==0
        data=view(j,b,acc['bufferView'])
        attributes[key]=(acc['count'],hashlib.sha256(data).hexdigest())
    material=j['materials'][p['material']]
    pbr=material['pbrMetallicRoughness'];assert pbr['roughnessFactor']==pbr['metallicFactor']==1
    maps={}
    for key, name in [('baseColorTexture','base'),('metallicRoughnessTexture','mr')]:
        tex=j['textures'][pbr[key]['index']]; assert pbr[key].get('texCoord',0)==0
        image=j['images'][tex['source']];assert image['mimeType']=='image/png'
        im=Image.open(io.BytesIO(view(j,b,image['bufferView'])))
        assert im.size==(2048,2048)
        pixel=np.array(im.convert('RGBA'))
        maps[name]=pixel
    return attributes,maps

def compare(approved,current):
    a,old=inspect(approved);b,new=inspect(current)
    assert a==b, 'geometry (position, normals, UV or indices) differs'
    result={'geometry_exact':True,'triangles':a['INDICES'][0]//3,'attributes':a,'maps':{}}
    for key in old:
        d=np.abs(old[key].astype(np.int16)-new[key].astype(np.int16))
        result['maps'][key]={'exact_pixels':bool(np.array_equal(old[key],new[key])),
                             'mae':float(d.mean()),'max_delta':int(d.max()),
                             'channel_mae':d.mean(axis=(0,1)).tolist()}
    result['maps']['mr']['R_zero']=bool((new['mr'][:,:,0]==0).all())
    result['maps']['mr']['G_roughness_median']=float(np.median(new['mr'][:,:,1]))
    result['maps']['mr']['B_metallic_median']=float(np.median(new['mr'][:,:,2]))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('approved');p.add_argument('current')
    args=p.parse_args()
    print(json.dumps(compare(args.approved,args.current),indent=2))
