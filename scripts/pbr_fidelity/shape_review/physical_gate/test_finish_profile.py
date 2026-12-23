import unittest,numpy as np
from .finish_profile import nomination
from .measure import srgb
class FinishTest(unittest.TestCase):
 def test_only_real_common_pigment_gain(self):
  p=np.full((3,2,4,3),.12,'f');q=np.full_like(p,.26);g=srgb(q[:,:,0]);g[1,1]=srgb(p[1,1,0]);p[2,:,1]=.26
  r=nomination(p,q,g,chunk=2);np.testing.assert_array_equal(r['permit'],[True,False,False])
 def test_no_extra_camera_votes_from_spectral_channels(self):
  p=np.ones((1,1,4,3),'f')
  with self.assertRaises(ValueError):nomination(p,p,p[:,:,0])
 def test_a_single_finish_must_explain_two_opposing_view_responses(self):
  p=np.full((1,2,4,3),.1,'f');p[:,0,2:]=.55;p[:,1,:2]=.55;q=np.full_like(p,.55);g=srgb(q[:,:,0])
  r=nomination(p,q,g);self.assertGreater(r['base'][0],3);self.assertLess(r['offer'][0],.001)
