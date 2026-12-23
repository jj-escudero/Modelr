"""Small independent positive and negative brights, no face or asset masks."""
import unittest
import numpy as np
from bake_incisions import detect
class Incisions(unittest.TestCase):
 def setUp(self):
  yy,xx=np.indices((88,88));self.ok=(xx>17)&(xx<70)&(yy>17)&(yy<70)
  self.a=np.repeat((50+110*np.exp(-((xx-43)**2+(yy-43)**2)/20))[...,None],3,axis=2).astype('f')
  self.b=self.a.copy();self.b[43,42:45]-=70
 def check(self,ref,expect,current=None):
  m,r=detect(self.a,self.b,self.b if current is None else current,ref,self.ok)
  self.assertEqual(bool(len(r)),expect);self.assertEqual(m[43,43]>0,expect)
 def test_added_groove(self):self.check(np.roll(self.a,2,axis=1),True)
 def test_original_slot_in_guide(self):self.check(np.roll(self.b,2,axis=1),False)
 def test_already_fixed(self):self.check(self.a,False,self.a)
 def test_masked_source(self):self.ok[:]=False;self.check(self.a,False)
 def test_not_enclosed(self):
  self.a[43:]=self.a[43];self.b=self.a.copy();self.b[43,42:45]-=70;self.check(self.a,False)
if __name__=='__main__':unittest.main()
