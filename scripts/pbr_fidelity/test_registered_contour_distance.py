import numpy as np,unittest
from registered_contour_distance import contour_errors
class Contour(unittest.TestCase):
 def setUp(self):
  self.g=np.full((64,64),100.);self.g[17:46,28:33]=50;self.m=np.ones(self.g.shape,bool)
 def test_alignment_not_mean(self):
  g=self.g;m=self.m;errs=contour_errors(g,[g,np.roll(g,2,axis=1),np.roll(g,9,axis=1)],m)
  self.assertEqual(errs[0].sum(),0);self.assertLess(errs[1].sum(),errs[2].sum())
 def test_constant_exposure_does_not_move_contour(self):
  self.assertEqual(contour_errors(self.g,[self.g+25],self.m)[0].sum(),0)
 def test_mask_and_no_receiver(self):
  m=self.m;m[:,38:]=False;b=self.g.copy();b[~m]=255
  self.assertEqual(contour_errors(self.g,[b],m)[0].sum(),0);self.assertFalse(contour_errors(self.g,[b],m&False)[0].any())
