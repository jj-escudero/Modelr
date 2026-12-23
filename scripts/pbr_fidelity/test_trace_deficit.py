import numpy as np
import unittest
from trace_deficit import deficit
class DeficitTest(unittest.TestCase):
 def inputs(self):
  n=24;x=np.arange(-12,13)
  host=np.full((n,len(x),3),170.)
  pigment=np.exp(-.5*(x/2.5)**2)[None,:,None]*np.array([-90,15,-42])
  return host+pigment,host,np.ones(host.shape[:2],bool)
 def test_accepts_persistent_loss_in_any_channel(self):
  for shift in range(3):
   g,h,m=self.inputs();g=np.roll(g,shift,axis=2);v=g.copy();v[4:15]=h[4:15]
   self.assertTrue(deficit(v,g,h,m)[0])
 def test_translation_exposure_and_sparse_disagreement(self):
  g,h,m=self.inputs()
  for v in [g+22,np.roll(g,2,axis=1),g.copy()]:
   v[::5]=h[::5];self.assertFalse(deficit(v,g,h,m)[0])
 def test_unobservable_change_abstains(self):
  g,h,m=self.inputs();m[:]=False;self.assertFalse(deficit(h,g,h,m)[0])
