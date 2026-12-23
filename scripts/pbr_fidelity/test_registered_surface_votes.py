import numpy as np,unittest
from scipy import sparse
from registered_surface_votes import footprint
class Test(unittest.TestCase):
 def run_case(self,uv,ids=None,act=None,face=None,pos=None):
  return footprint(np.array([uv]),np.arange(4).reshape(2,2) if ids is None else ids,np.array(act if act is not None else [1]*4,bool),np.array(face if face is not None else [0]*4),np.zeros((4,3)) if pos is None else pos,sparse.eye(2,format='csr',dtype=bool))
 def test_partial_coverage_not_one_whole_vote(self):
  r,i,w=self.run_case((.5,.5),act=[0,1,0,0]);np.testing.assert_equal(i,[1]);np.testing.assert_equal(w,[.25])
 def test_separate_chart_or_occluder_abstains(self):
  self.assertEqual(len(self.run_case((.5,.5),face=[0,0,0,1])[0]),0)
  p=np.zeros((4,3));p[3,0]=.2;self.assertEqual(len(self.run_case((.5,.5),pos=p)[0]),0)
 def test_zero_weight_background_is_irrelevant(self):
  ids=np.array([[0,-1],[-1,-1]]);self.assertEqual(self.run_case((0,0),ids=ids)[2][0],1);self.assertEqual(len(self.run_case((.1,0),ids=ids)[0]),0)
