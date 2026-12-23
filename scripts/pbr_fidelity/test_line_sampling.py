import unittest
import numpy as np
from guide_lines import filtered_target
class LineSampling(unittest.TestCase):
 def setUp(self):
  self.s=np.zeros((512,512),'f');self.s[10,20]=1;self.d=np.zeros((512,512,3),'f')+240;self.d[10,20]=[75,55,40]
  self.old=np.zeros_like(self.d)+110;self.z=np.zeros_like(self.s);self.src=np.array([[110,110,110]],'f')
 def read(self,x):return filtered_target(np.array([10.]),np.array([x]),self.s,self.d,self.old,self.z,self.src)
 def test_fractional_coverage_does_not_bleed_target(self):
  w,c=self.read(20.5);self.assertAlmostEqual(w[0],.5);np.testing.assert_equal(c[0],[75,55,40])
 def test_integer_preserves_texel(self):
  w,c=self.read(20.);self.assertEqual(w[0],1);np.testing.assert_equal(c[0],[75,55,40])
 def test_foreign_pigment_rejected(self):
  self.old[10,20]=20;self.assertEqual(self.read(20.4)[0][0],0)
 def test_depth_jump_rejected(self):
  self.z[10,20]=2;self.assertEqual(self.read(20.6)[0][0],0)
