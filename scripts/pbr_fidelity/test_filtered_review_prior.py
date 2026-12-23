import unittest,numpy as np
from filtered_review_prior import project
class Prior(unittest.TestCase):
 def test_uniform_surface_background_untouched(self):
  old=np.full((30,30,3),19,'B');m=np.ones(old.shape[:2],bool);m[:4]=False
  out,s=project(np.full((64,64,3),123,'B'),np.full((30,30,2),.2),m,old,width=2)
  self.assertTrue(s.any());self.assertTrue((out[s]==123).all());np.testing.assert_equal(out[~s],old[~s])
 def test_chart_break_is_not_blurred(self):
  old=np.zeros((24,24,3),'B');uv=np.zeros((24,24,2));uv[:,12:]=1;m=np.ones((24,24),bool)
  out,s=project(np.full((24,24,3),56,'B'),uv,m,old,width=2);self.assertFalse(s[:,11:13].any())
