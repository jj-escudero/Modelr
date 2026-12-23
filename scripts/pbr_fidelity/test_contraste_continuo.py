import unittest,numpy as np
from contraste_continuo import fade
class Transicion(unittest.TestCase):
 def setUp(self):
  self.a=np.full((2,6,3),100,'B');self.idx=np.arange(6)
  self.p=np.c_[[0,.001,.04,.5,.75,1],np.zeros((6,2))].astype('f');self.n=np.tile([0,0,1.],(6,1))
 def f(self,b):return fade(self.a,b,self.idx,self.p,self.n)
 def test_no_veto_neighbour_abstains(self):
  self.assertTrue(np.array_equal(self.f(self.a+20),self.a))
 def test_no_transfer_or_amplification(self):
  b=self.a.copy();b[0,1:5]=[140,80,110];b[1]=0
  z=self.f(b);self.assertTrue(np.all((z[0]>=np.minimum(self.a[0],b[0]))&(z[0]<=np.maximum(self.a[0],b[0]))))
  self.assertTrue(np.array_equal(z[1],self.a[1]));self.assertTrue(np.array_equal(z[0,0],self.a[0,0]))
  self.assertLess(z[0,1,0],z[0,2,0]);self.assertEqual(z[0,2,0],140)
 def test_already_identical(self):
  self.assertTrue(np.array_equal(self.f(self.a),self.a))
