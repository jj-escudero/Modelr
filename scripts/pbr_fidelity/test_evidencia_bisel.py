import unittest
import numpy as np
from evidencia_bisel import cuenca,signo_bisel
class BiselTests(unittest.TestCase):
 def setUp(self):
  self.x=x=np.linspace(-1.5,1.5,121);self.base=120+4*x;self.val=self.base-35*np.exp(-((x+.08)/.37)**4)+16*np.exp(-((x-.46)/.10)**2)
 def test_expected_and_opposite_light(self):
  self.assertTrue(cuenca(self.val,self.x,-1));self.assertFalse(cuenca(self.val,self.x,1));self.assertTrue(cuenca(self.val[::-1],self.x,1))
 def test_printed_mark_no_bipolar_flanks(self):
  for amp in (-45,0,45):
   self.assertFalse(cuenca(self.base+amp*np.exp(-(self.x/.4)**6),self.x,-1))
 def test_two_bright_shoulders_ambiguous(self):
  self.assertFalse(cuenca(self.val+18*np.exp(-((self.x+.61)/.10)**2),self.x,-1))
 def test_invalid_abstains(self):
  for x,s,li in [(self.x,self.val,0),(self.x[::-1],self.val,1),(self.x,self.val*np.nan,-1),(self.x[:9],self.val[:9],-1)]:
   self.assertFalse(cuenca(s,x,li))
 def test_shape_and_light_independent(self):
  rows=np.array([[i,.15,9] for i in range(16)]);flat=rows.copy();flat[:,1]=.003
  for s,l,e,v in [([rows,rows],[-12]*4,5,-1),([rows,flat],[-12]*4,5,0),([rows,rows[:8]],[-12]*4,5,0),([rows,rows],[-12,0,-12,-12],5,0),([rows,rows],[-12]*4,9,0)]:
   self.assertEqual(signo_bisel(s,l,e),v)
