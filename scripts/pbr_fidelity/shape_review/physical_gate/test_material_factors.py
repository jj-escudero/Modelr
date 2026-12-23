import io,json,struct,tempfile,unittest
from pathlib import Path
from PIL import Image
from .material_factors import compare

def make(path, *, n=1., shade=65, mr=45, pad=0, extra=False, off=0):
    chunks=[];data=bytearray(b'\0'*pad)
    def add(b):
        while len(data)%4:data.append(0)
        chunks.append(dict(buffer=0,byteOffset=len(data),byteLength=len(b)));data.extend(b)
    def png(c):
        stream=io.BytesIO();Image.new('RGB',(3,3),(c,c,c)).save(stream,format='PNG');return stream.getvalue()
    add(struct.pack('<9f',0,0,0,1,0,0,0,1,0));add(struct.pack('<9f',*([0,0,n]*3)))
    add(struct.pack('<6f',0,0,1,0,0,1));add(struct.pack('<3I',0,1,2));add(png(shade));add(png(mr))
    doc=dict(asset={'version':'2.0'},buffers=[dict(byteLength=len(data))],bufferViews=chunks,
        accessors=[dict(componentType=c,bufferView=i,count=3,type=t) for i,(c,t) in enumerate([(5126,'VEC3'),(5126,'VEC3'),(5126,'VEC2'),(5125,'SCALAR')])],
        meshes=[dict(primitives=[dict(attributes={'POSITION':0,'NORMAL':1,'TEXCOORD_0':2},indices=3,material=0)])],nodes=[dict(mesh=0)],scenes=[dict(nodes=[0])],scene=0,
        textures=[dict(source=i) for i in range(2)],images=[dict(mimeType='image/png',bufferView=i) for i in (4,5)],
        materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0),metallicRoughnessTexture=dict(index=1)))])
    if extra:doc['materials'][0]['normalTexture']={'index':1}
    if off:doc['accessors'][0]['byteOffset']=off
    js=json.dumps(doc).encode();js+=b' '*(-len(js)%4);data.extend(b'\0'*(-len(data)%4))
    path.write_bytes(struct.pack('<4sIIII',b'glTF',2,28+len(js)+len(data),len(js),0x4e4f534a)+js+struct.pack('<II',len(data),0x004e4942)+data)
class MaterialFactorTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.a,self.b=[Path(tmp.name)/x for x in ('a','b')];make(self.a)
    def test_repack_and_active_pigment(self):
        make(self.b,shade=64,pad=32);r=compare(self.a,self.b);self.assertTrue(r['onlyAlbedoCanDiffer']);self.assertEqual(r['changedTexturePixels'],{'albedo':9,'mr':0})
    def test_same_uv_is_not_same_shading(self):
        make(self.b,n=-1);r=compare(self.a,self.b);self.assertTrue(r['sameLayout']);self.assertFalse(r['onlyAlbedoCanDiffer'])
        make(self.b,mr=180);r=compare(self.a,self.b);self.assertTrue(r['sameActiveAttributes']['NORMAL']);self.assertFalse(r['onlyAlbedoCanDiffer'])
    def test_never_claim_albedo_only_with_unknown_inputs(self):
        for args in [dict(extra=True),dict(off=99)]:
            make(self.b,**args)
            with self.assertRaises(ValueError):compare(self.a,self.b)
