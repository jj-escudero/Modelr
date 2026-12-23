"""Integration: spatial fallback may not override a topology-based material abstention."""
from pathlib import Path
import tempfile,unittest,os,sys,subprocess
import numpy as np
from PIL import Image


class WorkerOwnership(unittest.TestCase):
 def test_unseen_nearly_coincident_sheet_is_not_painted(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);n=128
   xy=[(0,0),(1,0),(.5,1),(.5,-1)]
   v=np.array([(x,y,0)for x,y in xy]+[(x,y,.002*y)for x,y in xy],'<f4')
   f=np.array([[0,1,2],[1,0,3],[4,5,6],[5,4,7]],'<u4')
   tx=np.array([(4,64),(55,64),(30,12),(30,112),(70,64),(122,64),(96,12),(96,112)])
   uv=tx.astype('<f4')/127
   mesh=np.array([8,4],'<i4').tobytes()+v.tobytes()+np.zeros_like(v).tobytes()+uv.tobytes()+f.tobytes()
   y,x=np.indices((n,n));pix=np.stack([x,y],2);owner=np.full((n,n),-1,'i');pos=np.zeros((n,n,3),'<f4')
   for i,tri in enumerate(f):
    vert=tx[tri];b=(pix-vert[0])@np.linalg.inv((vert[1:]-vert[0]).T).T
    w=np.concatenate([1-b.sum(2,keepdims=True),b],2);hit=(w.min(2)>=0)&(owner<0)
    pos[hit]=.3*(w[hit]@v[tri]);owner[hit]=i
   keep=owner>=0;known=(owner==0)&(y<62);ids=np.flatnonzero(keep).astype('<i4')
   a=np.full((n,n,3),[12,26,99],'B');a[known]=[100,49,26];b=a.copy();b[known]=[208,49,26]
   ref=np.array([[[208,49,26],[12,26,99],[22,92,60],[49,45,46],[171,147,90],
                  [85,30,10],[109,115,137],[255,245,0]]],np.uint8)
   worker=Path(__file__).resolve().parents[1]/'pbr_occlusion_trial/app_worker.py'
   for mode in ('native','missing','malformed','trailing'):
    p=root/mode;p.mkdir();(p/'mesh.tmesh').write_bytes(mesh)
    for k,img in [('bake0',a),('bake1',b),('ref',ref)]:Image.fromarray(img).save(p/(k+'.png'))
    known.astype('B').tofile(p/'coverage.bin');ids.tofile(p/'index.bin');pos[keep].tofile(p/'pos.bin')
    np.tile(np.array([[0,0,1]],'<f4'),(len(ids),1)).tofile(p/'nrm.bin')
    if mode=='native':owner[keep].astype('<i4').tofile(p/'uv-owner.i32')
    if mode=='malformed':np.array([0],'<i4').tofile(p/'uv-owner.i32')
    if mode=='trailing':(p/'uv-owner.i32').write_bytes(owner[keep].astype('<i4').tobytes()+b'x')
    res=subprocess.run([sys.executable,'-B',str(worker),'atlas',str(p),str(p/'ref.png')],
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),capture_output=True)
    if mode in ('malformed','trailing'):
     self.assertNotEqual(res.returncode,0);self.assertFalse((p/'candidate.png').exists());continue
    self.assertEqual(res.returncode,0,res.stderr)
    out=np.array(Image.open(p/'candidate.png'));edit=(out!=b).any(2)
    self.assertTrue((edit&(owner==1)).any());self.assertFalse((edit&((owner>=2)|known)).any())
