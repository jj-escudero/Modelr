import numpy as np,unittest
from trajectory_anchor import after_handoff
class TrajectoryAnchor(unittest.TestCase):
 def setUp(self):
  self.p=np.full((2,2,3),.25,'f');self.q=self.p.copy();self.q[0,0]=.5
  self.ids=np.arange(4,dtype='<i4');self.ap=self.ids[:1];self.domain=np.array([[True,False],[True,True]])
  self.obs=np.array([[0,0,1],[0,1,1],[1,0,1],[1,1,0]],'f')
 def runstep(self,b,e):
  return after_handoff(self.p,self.q,self.ap,self.domain,self.ids,[self.obs],[(b,e)])[0]
 def test_stationary_decoder_preserves_accepted_even_if_codec_was_wrong(self):
  b=np.full_like(self.p,.75);np.testing.assert_equal(self.runstep(b,b),self.q)
 def test_only_suffix_is_added_and_untouched_or_occluded_keep_exact_checkpoint(self):
  b=np.full_like(self.p,.75);e=b+.125;r=self.runstep(b,e);np.testing.assert_equal(r[0,0],.625);np.testing.assert_equal(r[1,0],.375);np.testing.assert_equal(r[0,1],self.p[0,1]);np.testing.assert_equal(r[1,1],self.p[1,1])
 def test_reject_unwitnessed_historical_edit(self):
  self.ap=self.ids[:0]
  with self.assertRaises(ValueError):self.runstep(self.p,self.q)
