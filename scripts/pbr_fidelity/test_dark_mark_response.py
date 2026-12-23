import unittest
import numpy as np
from dark_mark_response import dark_mark_residual as calc
class TestDarkMarks(unittest.TestCase):
 def setUp(self):
  self.a=np.full((64,64),100.); self.g=self.a.copy(); self.g[26:34,28:35]-=30; self.m=np.ones(self.a.shape,bool)
 def test_adding_or_removing_a_mark_has_opposite_sign(self):
  r=calc(self.a,self.g,self.m);self.assertLess(r[30,30],-20);np.testing.assert_array_equal(-r,calc(self.g,self.a,self.m))
 def test_uniform_exposure_not_a_mark(self):
  np.testing.assert_allclose(calc(self.g,self.g+30,self.m),0,atol=1e-10)
 def test_background_is_not_evidence(self):
  m=self.m.copy();m[:,33:]=False;g=self.g.copy();g[~m]=255
  np.testing.assert_array_equal(calc(self.a,g,m),calc(self.a,self.g,m));self.assertFalse(calc(self.a,g,m)[~m].any())
 def test_no_receiver(self):
  self.assertFalse(calc(self.a,self.g,~self.m).any())
