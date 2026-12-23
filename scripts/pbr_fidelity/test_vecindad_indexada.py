import unittest,numpy as np
from vecindad_indexada import indexed_ring
class Topology(unittest.TestCase):
 def setUp(self):
  self.p=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,1,1]])
  self.f=np.array([[0,1,2],[1,0,3]])
 def test_weld_only_real_shared_edge(self):
  q=np.concatenate([self.p,self.p[[0,1]]]);f=np.array([[0,1,2],[6,5,3]])
  a=indexed_ring(q,f,self.p,self.f);self.assertIn(1,a[0]);self.assertIn(0,a[1])
  b=indexed_ring(q,f,q,f);self.assertNotIn(1,b[0])
 def test_nonmanifold_and_orientation(self):
  for f in [np.r_[self.f,[[0,1,4]]],np.array([[0,1,2],[0,1,3]])]:
   a=indexed_ring(self.p,f,self.p,f);self.assertEqual({0},set(a[0]))
 def test_reject_duplicate_and_malformed(self):
  for f in [self.f[[0,0]],[[0,1,2],[-1,0,3]],[[0,1,2],[1,0,5]]]:
   with self.assertRaises(ValueError):indexed_ring(self.p,self.f,self.p,f)
