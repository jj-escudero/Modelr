import unittest,numpy as np
from .shared_decoder_change import interval
class DecoderChange(unittest.TestCase):
 def test_differential_not_absolute_color(self):
  n=np.array([[[10,2],[4,20],[8,0]],[[-7,1],[9,-14],[4,5]]]);d=np.array([-12,24,7]);w=np.array([.25,.5]);v=interval(d+n@w,n,0)
  np.testing.assert_allclose(v,np.repeat(d[:,None],2,axis=1),atol=2e-6)
 def test_achromatic_finish_can_explain_all_change(self):
  n=np.ones((2,3,2))*20;y=np.ones((2,3))*12;v=interval(y,n,1)
  self.assertTrue((v[:,0]<0).all() and (v[:,1]>0).all())
 def test_contradiction_and_zero_width_polygon(self):
  self.assertIsNone(interval(np.array([[48,0,0],[0,0,0]]),np.zeros((2,3,2)),3))
  n=np.array([[[10,0],[0,10],[0,0]],[[0,0],[0,0],[0,0]]]);np.testing.assert_allclose(interval(n@np.array([1.,0.]),n,0),0,atol=2e-6)
