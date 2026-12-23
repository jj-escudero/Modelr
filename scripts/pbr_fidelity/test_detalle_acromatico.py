import unittest
import numpy as np
from detalle_acromatico import limitar
class TestDetalle(unittest.TestCase):
 def test_bordes(self):
  a=np.array([[250,95,85],[1,17,28],[123,155,8],[255,10,20]],'B');b=np.array([[255,115,105],[0,9,20],[122,156,10],[255,40,50]],'B');expected=np.array([[255,100,90],[0,16,27],[123,155,8],[255,10,20]],'B')
  self.assertTrue(np.array_equal(limitar(a,b),expected))
 def test_idempotente(self):
  r=np.random.default_rng(42);a=r.integers(0,256,(32,16,3),dtype='B');b=r.integers(0,256,a.shape,dtype='B');v=limitar(a,b)
  self.assertTrue(np.array_equal(v,limitar(a,v)));self.assertTrue(np.all(np.ptp(v.astype('i2')-a,axis=-1)==0))
 def test_tipo(self):
  with self.assertRaises(ValueError):limitar(np.ones((2,3)),np.ones((2,3)))
