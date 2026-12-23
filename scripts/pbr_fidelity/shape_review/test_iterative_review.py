"""Contract tests with a stub gate. These are not physical fidelity evidence."""
import json,struct,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
from iterative_review import FILES, GATE_DIR, chain, glb, sha, snapshot, write

def pad4(b,p=b'\0'):return b+p*((-len(b))%4)
def pack(j,b):
    b=pad4(b);j['buffers']=[{'byteLength':len(b)}];a=pad4(json.dumps(j).encode(),b' ')
    return struct.pack('<4sIIII',b'glTF',2,28+len(a)+len(b),len(a),0x4e4f534a)+a+struct.pack('<II',len(b),0x4e4942)+b

def setup(root):
    p=root/'parent';p.mkdir();(p/'mesh.tmesh').write_bytes(b'geometry-with-normals-and-uv')
    f=np.full((2,2,3),.2,'<f4');f.tofile(p/'albedo.f32');(1-f).tofile(p/'mr.f32')
    for k in ('albedo','mr'):
        a=np.fromfile(p/(k+'.f32'),'<f4').reshape(f.shape)
        Image.fromarray(np.floor(a*255+.5).astype('u1')).save(p/(k+'.png'))
    views=[];b=b''
    for name in ('mesh.tmesh','albedo.png','mr.png'):
        v=(p/name).read_bytes();views.append(dict(buffer=0,byteOffset=len(b),byteLength=len(v)));b+=pad4(v)
    j=dict(bufferViews=views,textures=[{'source':0},{'source':1}],images=[{'bufferView':1},{'bufferView':2}],
           materials=[{'pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicRoughnessTexture':{'index':1}}}])
    (p/'checkpoint.glb').write_bytes(pack(j,b))
    write(p/'snapshot.json',dict(schema=1,size=2,sha256={k:sha(p/k) for k in FILES}))
    return p

def stub(parent,out,idx,*,invalid=False):
    a=np.fromfile(parent/'albedo.f32','<f4').reshape(2,2,3)
    if idx is not None:a.reshape(4,3)[idx]=.8
    a.tofile(out);g=parent.parent/GATE_DIR;g.mkdir();png=g/'compuesto.png'
    Image.fromarray(np.floor(a*255+.5).astype('u1')).save(png)
    j,b=glb(parent/'checkpoint.glb');im=png.read_bytes()
    j['images'][0]['bufferView']=len(j['bufferViews']);j['bufferViews'].append(dict(buffer=0,byteOffset=len(b),byteLength=len(im)))
    if invalid:b=b'!'+b[1:]
    file=g/'compuesto.glb';file.write_bytes(pack(j,b+im))
    write(g/'decision.json',dict(estado='aplicar_solo_albedo',texeles=int(idx is not None),padre=sha(parent/'checkpoint.glb'),candidato=sha(file)))
    views=['front','left','back','right'];write(parent.parent/'request.json',{'references':dict.fromkeys(views,'fixture')})
    write(g/'fisico.json',{stage:{k:dict(gana=int(k=='left'),pierde=0,color_peor3=0,detalle_peor3=0) for k in views} for stage in ('nativa','intermedia','alterna')})

class Iterations(unittest.TestCase):
 def test_two_approvals_then_abstention(self):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);base=setup(root);initial=snapshot(base); seen=[]
        def action(p,out):
            state=snapshot(p);seen.append(state)
            i=len(seen)-1
            prev=np.fromfile(p/'albedo.f32','<f4').reshape(4,3)
            np.testing.assert_array_equal(prev[:i],np.full_like(prev[:i],.8))
            if i<2:stub(p,out,i)
        rows=chain(base,root/'final.f32',4,action,cache=(),reserve=lambda *_:True)
        self.assertEqual([r['result'] for r in rows],['approved','approved','abstained'])
        self.assertEqual((root/'final.f32').read_bytes(),(root/'iterative-decoder-review/round-02/accepted/albedo.f32').read_bytes())
        for r in seen:
            for k in ['mesh.tmesh','mr.png','mr.f32']:self.assertEqual(r['sha256'][k],initial['sha256'][k])
        self.assertEqual(snapshot(base),initial)
 def test_identity_missing_evidence_and_no_output(self):
    for mode in ('identity','no-evidence','no-offer'):
        with self.subTest(mode=mode),tempfile.TemporaryDirectory() as d:
            root=Path(d);p=setup(root)
            def action(p,out):
                if mode=='identity':stub(p,out,None)
                if mode=='no-evidence':out.write_bytes((p/'albedo.f32').read_bytes())
            rows=chain(p,root/'out',3,action,cache=())
            self.assertFalse((root/'out').exists());self.assertEqual(len(rows),1)
 def test_unverified_geometry_change_keeps_last_approved(self):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);p=setup(root)
        def action(p,out):
            second=p.parent.name.endswith('02')
            stub(p,out,int(second),invalid=second)
        rows=chain(p,root/'out',3,action,cache=(),reserve=lambda *_:True)
        self.assertEqual(rows[1]['result'],'unverified; retained last approval')
        self.assertEqual((root/'out').read_bytes(),(root/'iterative-decoder-review/round-01/accepted/albedo.f32').read_bytes())
 def test_default_no_lights_cannot_publish_even_after_positive_fit(self):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);p=setup(root)
        with self.assertRaises(ValueError):chain(p,root/'out',1,lambda *_:None,cache=(),reserve=None)
        chain(p,root/'out',1,lambda p,out:stub(p,out,0),cache=())
        meta=json.loads((root/'iterative-decoder-review/chain.json').read_text())
        self.assertEqual(meta['rounds'][0]['result'],'approved')
        self.assertFalse(meta['finalReserve']['approved']);self.assertEqual(meta['initial'],meta['final'])
        self.assertFalse((root/'out').exists())
 def test_reserved_veto_is_cumulative_and_never_used_for_search(self):
    for verdict in (False,True,'error'):
        with self.subTest(verdict=verdict),tempfile.TemporaryDirectory() as d:
            root=Path(d);p=setup(root);seen=[]
            def action(parent,dest):
                seen.append('proposal');stub(parent,dest,len(seen)-1)
            def reserve(parent,end,work):
                seen.append('reserve');self.assertEqual(parent,p)
                self.assertEqual(end.name,'accepted');self.assertEqual(end.parent.name,'round-02')
                if verdict=='error':raise ValueError('incomplete reserve')
                return verdict
            chain(p,root/'out',2,action,cache=(),reserve=reserve)
            self.assertEqual(seen,['proposal','proposal','reserve'])
            meta=json.loads((root/'iterative-decoder-review/chain.json').read_text())
            self.assertEqual((root/'out').exists(),verdict is True)
            self.assertEqual(meta['finalReserve']['approved'],verdict is True)
            self.assertEqual(meta['final'],meta['finalReserve']['provisional'] if verdict is True else meta['initial'])
if __name__=='__main__':unittest.main()
