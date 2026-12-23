"""Read-only comparison for Modelr's one-mesh GLBs. This is diagnostic:
it must NOT replace verify() or verify_native_repack() for approval."""
import argparse, io, json
from pathlib import Path
import numpy as np
from PIL import Image
from .glb import read

def _parts(path):
    doc, data = read(path)
    if (len(doc['buffers']) != 1 or 'uri' in doc['buffers'][0]
            or len(doc['meshes']) != 1 or len(doc['meshes'][0]['primitives']) != 1
            or len(doc['materials']) != 1):
        raise ValueError('expected a single embedded Modelr mesh/material')
    # CLOSED format: extra texture slots/skins/morphs/animations can change
    # shading independently of the two active PBR images.
    allowed={'asset','buffers','bufferViews','accessors','meshes','images','nodes','scenes','scene','materials','textures','samplers'}
    mat=doc['materials'][0];pbr=mat.get('pbrMetallicRoughness',{})
    if (set(doc)-allowed or set(mat)-{'name','pbrMetallicRoughness','doubleSided','alphaMode','alphaCutoff'}
            or set(pbr)-{'baseColorTexture','metallicRoughnessTexture','baseColorFactor','roughnessFactor','metallicFactor'}
            or len(doc['images'])!=2 or len(doc['textures'])!=2 or len(doc['accessors'])!=4
            or any(set(t)-{'source','sampler','name'} for t in doc['textures'])
            or any(set(n)-{'mesh','matrix','children','translation','rotation','scale','name'} for n in doc['nodes'])
            or any(set(s)-{'nodes','name'} for s in doc['scenes'])
            or set(doc['meshes'][0])-{'name','primitives'}):
        raise ValueError('only static two-map Modelr materials are supported')
    size=doc['buffers'][0]['byteLength']
    if not 0 <= len(data)-size <= 3: raise ValueError('bad BIN length')
    def view(index):
        v=doc['bufferViews'][index]
        off,n=v.get('byteOffset',0),v['byteLength']
        if v['buffer']!=0 or off<0 or n<1 or off+n>size: raise ValueError('bad buffer view')
        return v,memoryview(data)[off:off+n]
    p=doc['meshes'][0]['primitives'][0]
    if (set(p)-{'attributes','indices','mode','material'} or set(p['attributes'])!={'POSITION','NORMAL','TEXCOORD_0'} or p.get('mode',4)!=4
            or p['material']!=0 or 'targets' in p):raise ValueError('unsupported primitive')
    def attribute(index,types,width,kind):
        ac=doc['accessors'][index];vt=ac['componentType']
        if ac['type']!=kind or vt not in types or ac.get('normalized') or 'sparse' in ac:
            raise ValueError('unsupported accessor format')
        v,raw=view(ac['bufferView']);dtype=np.dtype(types[vt]);n=ac['count']
        off=ac.get('byteOffset',0);stride=v.get('byteStride',width*dtype.itemsize)
        if n<1 or off<0 or stride<width*dtype.itemsize or off+(n-1)*stride+width*dtype.itemsize>len(raw):
            raise ValueError('accessor outside view')
        a=np.ndarray((n,width),dtype=dtype,buffer=raw,offset=off,strides=(stride,dtype.itemsize)).copy()
        if not np.isfinite(a).all():raise ValueError('non-finite geometric attribute')
        return a
    geo={k:attribute(p['attributes'][k],{5126:'<f4'},w,t) for k,w,t in
         [('POSITION',3,'VEC3'),('NORMAL',3,'VEC3'),('TEXCOORD_0',2,'VEC2')]}
    idx=attribute(p['indices'],{5121:'u1',5123:'<u2',5125:'<u4'},1,'SCALAR')
    if (len(idx)%3 or idx.max()>=len(geo['POSITION']) or
        any(len(a)!=len(geo['POSITION']) for a in geo.values())):raise ValueError('incompatible geometry')
    geo['indices']=idx
    maps={}
    for role,prop in [('albedo','baseColorTexture'),('mr','metallicRoughnessTexture')]:
        ref=pbr[prop]
        if set(ref)-{'index','texCoord'} or ref.get('texCoord',0)!=0:raise ValueError('unsupported texture coordinates')
        im=doc['images'][doc['textures'][ref['index']]['source']]
        if im.get('mimeType')!='image/png' or 'uri' in im:raise ValueError('expected embedded PNG')
        _,raw=view(im['bufferView'])
        with Image.open(io.BytesIO(raw)) as png:
            if png.format!='PNG' or png.mode not in ('RGB','RGBA'):raise ValueError('expected an RGB8/RGBA8 Modelr PNG')
            maps[role]=np.asarray(png.convert('RGBA')).copy()
    # Do not silently ignore differences e.g. in transforms, texture
    # coordinates, materials, alpha behavior or samplers. Offset/packing and
    # accessor metadata are not themselves a shading-normal or pigment edit.
    omit={'asset','buffers','bufferViews','accessors','images','meshes'}
    semantics={k:v for k,v in doc.items() if k not in omit}
    semantics['meshMetadata']={k:v for k,v in doc['meshes'][0].items() if k!='primitives'}
    semantics['primitiveMetadata']={k:v for k,v in p.items() if k not in ('attributes','indices')}
    return geo,maps,semantics

def compare(a,b):
    x,u,s=_parts(a);y,v,t=_parts(b)
    same={k:np.array_equal(x[k],y[k]) for k in x}
    pixels={k:(int((u[k]!=v[k]).any(2).sum()) if u[k].shape==v[k].shape else None) for k in u}
    layout=all(same[k] for k in ('POSITION','indices','TEXCOORD_0'))
    return dict(sameLayout=layout,sameActiveAttributes=same,sameSceneAndMaterialSettings=s==t,
                changedTexturePixels=pixels,
                onlyAlbedoCanDiffer=bool(layout and same['NORMAL'] and s==t and pixels['mr']==0))

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('left',type=Path);cli.add_argument('right',type=Path)
    args=cli.parse_args();print(json.dumps(compare(args.left,args.right),indent=2))
