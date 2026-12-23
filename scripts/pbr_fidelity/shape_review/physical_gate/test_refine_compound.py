import unittest,numpy as np
from physical_gate.surface_descent import refine_compound
class Refinement(unittest.TestCase):
 def test_only_same_rerendered_mask_may_be_accepted(self):
  f=np.ones((2,2),bool);x=np.zeros_like(f);w=f.copy();w[0,0]=False
  action,subset=refine_compound(f,w,x,False)
  self.assertEqual(action,'retest');np.testing.assert_equal(subset,w)
  self.assertEqual(refine_compound(subset,w,x,False)[0],'accept')
 def test_damage_without_localizable_remainder_fails_closed(self):
  f=np.ones(4,bool);x=np.zeros(4,bool)
  self.assertEqual(refine_compound(f,f,x,True)[0],'abstain')
  x[1]=True;action,mask=refine_compound(f,f,x,True)
  self.assertEqual(action,'retest');np.testing.assert_equal(mask,~x)
  self.assertEqual(refine_compound(f,~f,x,False)[0],'abstain')
  with self.assertRaises(ValueError):refine_compound(~f,f,x,False)
