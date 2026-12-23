import unittest,numpy as np
from .joint_pigment import project
from .measure import srgb
class Joint(unittest.TestCase):
 def test_chroma_required_with_no_required_axis(self):
  c=np.full((2,2,3),.25);d=np.array([[20,0,0],[0,-20,0]])
  r=project(c,d,srgb(c[0]),roundoff=0);self.assertTrue(r['admitted']);np.testing.assert_allclose(r['delta'],[10,-10,0],atol=1e-5)
 def test_unchanged_under_realizable_independent_lamp_response(self):
  c=np.full((2,2,3),.13);c[1]+=.14;d=np.array([[0,0,0],[40,40,40]])
  n=np.array([[[.14,-.01,.07]],[[.07,.11,-.03]]]);target=c[0]+np.array([.9,.4])[:,None]*n[:,0]
  r=project(c,d,srgb(target),n);self.assertTrue(r['admitted']);np.testing.assert_allclose(r['delta'],0,atol=1e-7)
 def test_certified_error_reduction_for_hidden_mixtures(self):
  rng=np.random.default_rng(77)
  for _ in range(10):
   c=rng.uniform(.03,.55,(7,2,3));d=rng.uniform(-15,45,(7,3));w=rng.dirichlet(np.ones(7));y=w@d
   g=srgb((w@c.reshape(7,6)).reshape(2,3));r=project(c,d,g);self.assertTrue(r['admitted'])
   reduction=y@y-(y-r['delta'])@(y-r['delta']);self.assertGreaterEqual(reduction+1e-5,r['certifiedReduction'])
