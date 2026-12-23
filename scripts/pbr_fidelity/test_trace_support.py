import unittest
import numpy as np
from trace_support import support
class SupportTest(unittest.TestCase):
 def scene(self,blank=False):
  y,x=np.indices((120,220));p=np.column_stack([np.full(67,60.),np.linspace(40,175,67)])
  def make(end):
   z=np.where((x<end)[:,:,None],[204.,195.,181.],[55.,45.,40.])
   if not blank:z+=np.exp(-.5*((y-60)/3)**2)[:,:,None]*[-14.,-83.,-104.]*(x<end)[:,:,None]
   return z
  m=np.zeros((120,220,3));m[:,:,1]=np.where(x<147,60,220)
  return p,make(172),make(147),m,np.ones(x.shape,bool)
 def test_separate_material_limits(self):
  r=support(*self.scene());e=r['edges'][1];self.assertTrue(e['confirmed'])
  self.assertLess(abs(r['c'][e['recipient'],1]-146),2);self.assertLess(abs(r['c'][e['guide'],1]-171),2)
 def test_missing_data_is_not_material(self):
  p,g,a,m,v=self.scene();v[:,147:]=False
  r=support(p,g,a,m,v);self.assertFalse(r['edges'][1]['confirmed'])
 def test_blank_or_missing_core_abstains(self):
  self.assertIsNone(support(*self.scene(True)))
  p,g,a,m,v=self.scene();v[:]=False;self.assertIsNone(support(p,g,a,m,v))
