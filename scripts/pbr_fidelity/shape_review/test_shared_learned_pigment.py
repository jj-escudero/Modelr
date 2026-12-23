import unittest
import numpy as np
from shared_learned_pigment import common_delta
class CommonPigment(unittest.TestCase):
 def test_closest_point_is_not_camera_weighted_mean(self):
  values=[[[1,0,0],[0,2,0]],[[1,0,0],[4,0,0]],[[1,0,0],[-2,0,0]]]
  np.testing.assert_allclose(common_delta(values),[[.8,.4,0],[1,0,0],[0,0,0]],atol=1e-6)
 def test_three_dimensional_and_degenerate_hulls(self):
  for vals,w in [([[1,0,0],[0,1,0],[0,0,1]],[1/3]*3),([[1,0,0],[0,1,0],[0,0,1],[-1,-1,-1]],[0]*3),([[1,2,-1]]*3,[1,2,-1]),([[1,0,0],[0,1,0],[0,0,0]],[0]*3)]:
   np.testing.assert_allclose(common_delta([vals])[0],w,atol=1e-6)
 def test_every_view_agrees_and_input_order_does_not_break_it(self):
  rng=np.random.default_rng(42);v=rng.uniform(-1,1,(1024,6,3));d=common_delta(v)
  self.assertTrue(np.all(np.einsum('nic,nc->ni',v,d)+1e-7>=(d*d).sum(-1)[:,None]));np.testing.assert_allclose(common_delta(v[:,::-1]),d,atol=1e-7)
  with self.assertRaises(ValueError):common_delta(np.full((1,2,3),np.nan))
