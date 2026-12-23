import unittest,numpy as np
from side_guide_geometry import compare_side_views
class SideLabels(unittest.TestCase):
 def setUp(self):
  a=np.zeros((100,100),bool);a[20:81,20:44]=1;a[63:81,20:80]=1
  self.m={'left':a,'right':a[:,::-1]}
 def test_keep_truth_and_refuse_swap(self):
  self.assertEqual(compare_side_views(self.m,self.m)['status'],'supported')
  self.assertEqual(compare_side_views({'left':self.m['right'],'right':self.m['left']},self.m)['status'],'contradicted')
 def test_symmetric_or_opaque_cannot_decide(self):
  d=dict.fromkeys(('left','right'),self.m['left'])
  self.assertEqual(compare_side_views(d,d)['status'],'indeterminate')
  self.assertEqual(compare_side_views(dict.fromkeys(d,np.ones((100,100),bool)),self.m)['status'],'indeterminate')
