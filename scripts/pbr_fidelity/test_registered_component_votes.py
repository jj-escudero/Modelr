import unittest
import numpy as np
from registered_component_votes import _quality,votes
class Components(unittest.TestCase):
 def test_false_extension(self):
  r=np.zeros((20,30),'i');r[5:15,10:20]=1;p=r.copy();p[5:15,20:25]=1
  np.testing.assert_allclose(_quality(r,p)[r>0],2/3);self.assertEqual(_quality(r,p)[8,23],0)
 def test_tied_split(self):
  r=np.ones((4,8),'i');p=r.copy();p[:,4:]=2;self.assertFalse(_quality(r,p).any())
 def test_recovers_disk(self):
  y,x=np.indices((100,100));a=100.-45*((x-50)**2+(y-50)**2<100);m=np.ones(a.shape,bool);n,w,l=votes(a,a*0+100,a+12,m);self.assertGreater(w.sum(),0);self.assertEqual(l.sum(),0)
