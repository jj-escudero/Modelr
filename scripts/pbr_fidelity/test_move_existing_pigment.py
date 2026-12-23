import unittest
import numpy as np
from move_existing_pigment import displacements,resample
class Tests(unittest.TestCase):
 def test_translation(self):
  y,x=np.indices((120,120));r=np.exp(-((y-55)**2+(x-55)**2)/75)*80;g=np.roll(r,2,axis=1);p=np.zeros_like(r);m=np.ones(r.shape,bool)
  v,test=displacements(p,r,g,m,3);q=resample(r[...,None],v,m)[...,0]
  self.assertLess(abs(q-g)[test].mean(),abs(r-g)[test].mean())
  self.assertEqual(resample(np.zeros((*m.shape,3)),v,m).max(),0)
 def test_no_signal(self):
  a=np.zeros((40,40));mask=np.ones(a.shape,bool);v,_=displacements(a,a,np.eye(40),mask,2);self.assertEqual(abs(v).max(),0)
