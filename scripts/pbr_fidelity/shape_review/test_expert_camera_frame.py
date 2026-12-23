import unittest
import numpy as np
from expert_camera_frame import C,VIEWS,frame,to_front,from_front,controls_to_front
class ExpertCameraFrameTests(unittest.TestCase):
 def test_proper_rotation_and_upright_donor(self):
  for i,s in enumerate(VIEWS):
   f=frame(s);np.testing.assert_equal(f.R.T@f.R,np.eye(3));self.assertEqual(round(np.linalg.det(f.R)),1)
   self.assertEqual(sorted(f.source),list(range(6)));self.assertEqual((f.source[0],f.turns[0]),(i,0))
   np.testing.assert_equal(C[0]@f.R,C[i])
 def test_every_pixel_on_a_real_3d_lattice_and_inverse(self):
  y,x=np.indices((7,7));xy=np.stack([x-3,y-3,np.full_like(x,2)],-1)
  orig=np.stack([xy@c for c in C]);rgb=np.arange(6*7*7*3).reshape(6,7,7,3)
  for s in VIEWS:
   f=frame(s);pixels=to_front(orig,s)@f.R.T
   for j,c in enumerate(C):np.testing.assert_equal(pixels[j]@c.T,xy)
   np.testing.assert_equal(from_front(to_front(rgb,s),s),rgb)
 def test_control_vectors_and_background(self):
  rng=np.random.default_rng(42);p=rng.uniform(.25,.75,(6,7,7,3)).astype('f');n=rng.uniform(0,1,p.shape).astype('f');p[:,0]=1;n[:,0]=1
  for s in VIEWS:
   f=frame(s);P,N=controls_to_front(p,n,s);hit=to_front(~np.all(p==1,-1),s)
   np.testing.assert_equal(P[~hit],1);np.testing.assert_equal(N[~hit],1)
   np.testing.assert_allclose((P-.5)[hit],to_front((p-.5)@f.R.T,s)[hit],atol=6e-8)
   np.testing.assert_allclose((N-.5)[hit],to_front((n-.5)@f.R.T,s)[hit],atol=6e-8)
if __name__=='__main__':unittest.main()
