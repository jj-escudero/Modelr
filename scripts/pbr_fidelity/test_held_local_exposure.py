import unittest,numpy as np
from held_local_exposure import illumination
class Held(unittest.TestCase):
 def setUp(self):
  self.a=np.full((64,64,3),.2);self.m=np.ones(self.a.shape[:2],bool)
 def test_achromatic_gain(self):
  f,s=illumination(self.a,self.a*1.4,self.m,sigma=8,tile=4);np.testing.assert_allclose(f[s],1.4)
 def test_held_tile_cannot_train_its_own_correction(self):
  b=self.a.copy();b[16:20,16:20]=.6;f,s=illumination(self.a,b,self.m,sigma=8,tile=4);np.testing.assert_allclose(f[16:20,16:20],1.)
 def test_no_evidence(self):
  f,s=illumination(self.a,self.a,self.m&False);self.assertFalse(s.any());self.assertTrue((f==1).all())
