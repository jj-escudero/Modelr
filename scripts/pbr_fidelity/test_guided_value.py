"""Small requirements independent of character or vehicle colour."""
import unittest
import numpy as np
from guided_value import perview
from component_value import same_finish
class Value(unittest.TestCase):
 def setUp(self):
  self.a=np.zeros((48,48,3),'f')+[90,100,86];self.m=np.ones(self.a.shape[:2],bool)
 def test_noop_equal_candidates(self):
  score,_,_=perview(self.a,self.a,self.a*.66,self.m);self.assertFalse(score.any())
 def test_already_supported_value_veto(self):
  s,_,v=perview(self.a,self.a*.72,self.a,self.m);self.assertFalse(s.any());self.assertTrue(v[20,20])
 def test_pigment_change_is_not_exposure(self):
  target=np.zeros_like(self.a)+[18,110,158]
  s,_,_=perview(self.a,target,target,self.m);self.assertFalse(s.any())
 def test_guide_and_trial_joint_darkening(self):
  s,step,no=perview(self.a,self.a*.77,self.a*.72,self.m);self.assertGreater(s[20,20],.8);self.assertLess(step[20,20],0);self.assertFalse(no.any())
 def test_separate_material_by_finish_not_unused_R(self):
  base=np.array([[0,56,12]],'B')
  self.assertTrue(same_finish(base,np.array([[255,56,12]],'B'))[0])
  self.assertFalse(same_finish(base,np.array([[0,92,12]],'B'))[0])
  self.assertFalse(same_finish(base,np.array([[0,56,52]],'B'))[0])
if __name__=='__main__':unittest.main()
