from pathlib import Path
import tempfile,unittest,subprocess,sys,os,json,hashlib
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent

class GateCommand(unittest.TestCase):
 def test_import_from_unrelated_cwd(self):
    with tempfile.TemporaryDirectory() as d:
        cmd='import sys;sys.path.insert(0,sys.argv[1]);from physical_gate import gate,cli,render,selection;assert "bpy" not in sys.modules'
        subprocess.run([sys.executable,'-I','-B','-c',cmd,str(HERE.parent)],cwd=d,check=True)
 def test_identity_exits_without_render_or_history(self):
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);parent=d/'parent';parent.mkdir();offer=d/'proposal.f32'
        img=np.zeros((4,4,3),dtype='u1');Image.fromarray(img).save(parent/'albedo.png')
        vals=np.zeros_like(img,dtype='<f4');vals.tofile(offer)
        names=['mesh.tmesh','mr.png','mr.f32','albedo.f32','checkpoint.glb','albedo.png']
        for k in names:
            if k!='albedo.png':(parent/k).write_bytes(b'') # never rendered in identity case
        sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        sums={k:sha(parent/k) for k in names}
        (parent/'snapshot.json').write_text(json.dumps({'sha256':sums}))
        (d/'proposal-atlas.json').write_text(json.dumps(dict(parent=sums,proposal=sha(offer),reviewSteps=1)))
        (d/'request.json').write_text(json.dumps(dict(references=dict.fromkeys(('front','left','right','back'),'/unused'))))
        subprocess.run([str(HERE/'physical-gate'),parent,offer,d/'out'],cwd='/',env={**os.environ,'PBR_PYTHON':sys.executable,'BLENDER':'nonexistent','NATIVE_REVIEW_CAMERAS':'nonexistent'},check=True)
        self.assertFalse((d/'out').exists())
        self.assertEqual(json.loads((d/'revision-ia-regional/decision.json').read_text())['estado'],'conservar_padre')

if __name__=='__main__':unittest.main()
