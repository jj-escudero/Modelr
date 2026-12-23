import unittest,numpy as np
from .pigment_interval import bounds,conservative
from .measure import linear,srgb
class Intervals(unittest.TestCase):
 def test_equal_appearance_cannot_prove_pigment(self):
  c=np.full((2,2,3),.2);d=np.array([[0,0,0],[35,-20,8]])
  v=bounds(c,d,srgb(c[0]));np.testing.assert_allclose(conservative(v),0);np.testing.assert_allclose(v[1],[-20,0],atol=1e-7)
 def test_two_exposures_one_material_and_outside(self):
  a=np.array([[[.12,.15,.13],[.18,.16,.12]],[[.28,.07,.12],[.31,.08,.105]]]);d=np.array([[0,0,0],[32,-23,0]])
  g=srgb(a[1]/np.array([.78,1.32])[:,None]);s=conservative(bounds(a,d,g,1))
  self.assertGreater(s[0],26);self.assertLess(s[1],-18);self.assertEqual(s[2],0)
  self.assertIsNone(bounds(a,d,np.array([[45,213,50],[30,190,20.]])))
 def test_planted_admissible_mixture_is_never_excluded(self):
  r=np.random.default_rng(42)
  for _ in range(8):
   c=r.uniform(.015,.6,(9,2,3));d=r.uniform(-36,36,(9,3));w=r.dirichlet(np.ones(9));ex=r.uniform(.75,1.3,2)
   v=bounds(c,d,srgb((w@c.reshape(9,6)).reshape(2,3)/ex[:,None]),.3);self.assertIsNotNone(v)
   y=w@d;self.assertTrue(np.all(v[:,0]<=y+1e-6) and np.all(v[:,1]>=y-1e-6))
 def test_no_access_to_clipped_sensor(self):
  self.assertIsNone(bounds(np.ones((1,2,3)),np.zeros((1,3)),np.zeros((2,3))))
