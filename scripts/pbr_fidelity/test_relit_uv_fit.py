import unittest
import numpy as np
from relit_uv_fit import solve
class Relit(unittest.TestCase):
 def test_differently_lit_views_of_one_texel(self):
  r=np.zeros((3,4),int); w=np.full((3,4),.25); j=np.array([40,200,0]); v=solve(r,w,[4,20,-90],j,[.01],[1,1,1],damp=.0001)
  self.assertAlmostEqual(v[0],.1,places=6)
 def test_blind_ray_does_not_create_pigment(self):
  r=np.zeros((1,4),int); self.assertEqual(solve(r,np.ones((1,4))*.25,[45],[0],[.05],[1])[0],0)
 def test_no_negative_transport(self):
  with self.assertRaises(ValueError):solve(np.zeros((1,4),int),np.ones((1,4))*.25,[45],[-1],[.05],[1])
