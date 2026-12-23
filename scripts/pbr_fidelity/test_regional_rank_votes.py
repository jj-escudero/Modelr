import unittest
import numpy as np
from regional_rank_votes import votes
class Rank(unittest.TestCase):
 def test_oriented_and_hidden(self):
  y,x=np.indices((80,80));g=np.array(40+12*np.cos(x/4)+18*np.cos(y/7),'f');m=np.ones(g.shape,bool);m[:10]=False
  n,w,l=votes(g,-g,g+30,m);self.assertGreater(n.sum(),100);np.testing.assert_equal(w,n);self.assertFalse(l.any());self.assertFalse(n[~m].any());self.assertEqual(n[0,0],0)
  _,w,l=votes(g,g,g*1.1+20,m);self.assertFalse(w.any() or l.any())
 def test_flat(self):
  a=np.zeros((80,80));m=np.ones(a.shape,bool);self.assertFalse(any(z.any() for z in votes(a,a,a,m)))
