"""Integration: corrected view observations, not inpaint deltas, drive filled holes."""
from pathlib import Path
import tempfile, unittest, os, sys, subprocess
import numpy as np
from PIL import Image

class WorkerDonors(unittest.TestCase):
 def test_donors_and_inpaint_are_not_interchangeable(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp); n=64
   # Two faces joined in 3D but separated in UV.
   v=np.array([(0,0,0),(1,0,0),(0,1,0),(0,0,0),(1,0,0),(0,-1,0)],'<f4')
   uv=np.array([(1,1),(24,1),(1,24),(36,1),(60,1),(36,24)],'<f4')/63
   (p/'mesh.tmesh').write_bytes(np.array([6,2],'<i4').tobytes()+v.tobytes()+np.zeros_like(v).tobytes()+uv.tobytes()+np.arange(6,dtype='<u4').tobytes())
   y,x=np.indices((n,n));known=(x>=1)&(y>=1)&(x+y<=25)
   surface=known|((x>=36)&(y>=1)&((x-36)/24+(y-1)/23<=1))
   ids=np.flatnonzero(surface).astype('<i4');ids.tofile(p/'index.bin')
   known.astype('u1').tofile(p/'coverage.bin')
   # All 3D-nearest donors are outside the final local filter radius; this
   # isolates the atlas/material handoff, not its unrelated proximity filter.
   xyz=np.zeros((len(ids),3),'<f4');xyz[:,0]=known.ravel()[ids]
   xyz.tofile(p/'pos.bin');np.ones_like(xyz).tofile(p/'nrm.bin')
   before=np.full((n,n,3),[30,60,90],'u1');before[known]=[110,60,20]
   after=np.full_like(before,[45,42,100]);after[known]=[170,80,40]
   Image.fromarray(before).save(p/'bake0.png');Image.fromarray(after).save(p/'bake1.png')
   worker=Path(__file__).resolve().parents[1]/'pbr_occlusion_trial'/'app_worker.py'
   subprocess.run([sys.executable,'-B',str(worker),'atlas',str(p),str(p/'bake1.png')],check=True,
                  env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
   out=np.array(Image.open(p/'candidate.png'))
   np.testing.assert_array_equal(out[5,40],[170,80,40])
   np.testing.assert_array_equal(out[known],after[known])
   np.testing.assert_array_equal(out[~surface],after[~surface])

if __name__=='__main__':unittest.main()
