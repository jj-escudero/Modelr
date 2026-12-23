import unittest
import numpy as np
from .optical_islands import islands
class OpticalIslands(unittest.TestCase):
 def test_transitive_views_and_occlusion(self):
  p=np.array([[4,4],[4,6],[24,24],[4,5]])
  q=np.array([[5,5],[20,20],[20,21],[4,5]])
  ok=np.array([1,1,1,0],bool)
  n,c,imgs=islands([(p,ok,32),(q,ok,32)],1)
  self.assertEqual(n,2);self.assertEqual(len(set(c[:3])),1);self.assertNotEqual(c[0],c[3]);self.assertEqual(imgs[0][25,25],c[0]);self.assertEqual(imgs[1][10,10],-1)
 def test_invalid_visible_offscreen(self):
  with self.assertRaises(ValueError):islands([(np.array([[-2,3]]),np.ones(1,bool),5)])
