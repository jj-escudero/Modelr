import unittest,numpy as np
from regional_vote_fraction import choose
class Vote(unittest.TestCase):
 def setUp(self):
  self.m=np.zeros((3,2,2,1)); self.m[0,:,:]=10; self.w=self.m*.4;self.l=self.m*.1;self.n=self.m;self.a=self.m*0
 def result(self):return choose(self.m,self.w,self.l,self.n,self.a)[0][0]
 def test_ties_not_wins(self):
  self.w[:]=self.l[:]=0;self.assertFalse(self.result().any())
 def test_both_strata_must_agree(self):
  self.w[:,:,0]=0;self.assertFalse(self.result().any())
 def test_observed_opposing_view_vetoes_only_that_offer(self):
  self.m[1,0]=10;self.l[1,0]=6;np.testing.assert_equal(self.result(),[0,1])
 def test_high_amplitude_sparse_win_not_majority(self):
  self.n[:,0]*=10;self.w[0,1]+=3;np.testing.assert_equal(self.result(),[0,1])
