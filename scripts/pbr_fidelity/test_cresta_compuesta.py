import unittest,numpy as np
from cresta_compuesta import riesgo
class RidgeTests(unittest.TestCase):
 def setUp(self):
  self.m=np.full((47,63),120,'f');self.p=self.m.copy();self.p[12:36,30:32]=170
 def test_only_new_ridge(self):
  z=[self.m]*3;pos,neg=riesgo([*z,self.p,self.m],3);self.assertGreater(pos[21,30],49);self.assertEqual(0,neg.max())
  a,b=riesgo([*z,self.m,self.p],3);np.testing.assert_equal(a,neg);np.testing.assert_equal(b,pos)
 def test_guide_or_either_source_supports_with_tolerance(self):
  for i in range(3):
   z=[self.m]*3;z[i]=np.roll(self.p,1,1);a,b=riesgo([*z,self.p,self.m],3);self.assertEqual(0,a.max())
 def test_basecolor_offset_is_not_detail(self):
  a,b=riesgo([self.m]*3+[self.m+55,self.m],6);self.assertEqual(0,a.max()+b.max())
 def test_invalid_fails(self):
  with self.assertRaises(ValueError):riesgo([self.m]*4,3)
  with self.assertRaises(ValueError):riesgo([self.m]*5,60)
