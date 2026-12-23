import unittest
import numpy as np
from .symmetry_donor import reflect,reflection_plane,justified
class SymmetryTests(unittest.TestCase):
 def test_affine_reflection_and_ambiguous_thin_plane(self):
  rng=np.random.default_rng(99);p=rng.uniform(-.35,.35,(220,3));p[:,0]=abs(p[:,0])+.07
  n=rng.normal(size=p.shape);n/=np.linalg.norm(n,axis=1,keepdims=True)
  x=np.vstack([p,reflect(p,[1,0,0],.025)]);norm=np.vstack([n,reflect(n,[1,0,0],0)])
  a,_,u,o=reflection_plane(x,norm,[.025,0,0]);self.assertGreater(a,.99)
  np.testing.assert_allclose(reflect(p,u,o),x[220:],atol=1e-10)
 def test_anchors_can_veto(self):
  x=np.array([[0,0,0.]]);n=np.array([[1.,0,0]]);p=np.array([[20,80,40]]);a=np.zeros_like(p)
  anchor=np.array([[0,0,0],[0,.01,0],[0,0,.01],[0,.01,.01]])
  f=lambda err:justified(x,n,reflect(x,[1,0,0],.1),-n,a,p,anchor,np.repeat(n,4,0),np.array(err),plane=[1,0,0],offset=.1)
  np.testing.assert_array_equal(f([1,1,1,1])[0],p)
  np.testing.assert_array_equal(f([1,1,11,1])[0],a)

class ShiftedPigment(unittest.TestCase):
 def test_different_base_color_can_still_share_a_pattern(self):
  from .symmetry_donor import transport
  t=np.array([[.2,0,0]]);n=np.array([[1.,0,0]]);p=-t;an=np.tile(n,(8,1))
  a=np.c_[np.full(8,.20),np.arange(8)*.005,np.zeros(8)]
  def apply(a,bias):
   return transport(t,n,p,-n,np.array([[70,70,70]]),np.array([[25,80,40]]),
                    a,an,bias,plane=np.array([1.,0,0]),offset=0)
  rr=np.tile([30,-15,6],(8,1));val,ok=apply(a,rr)
  self.assertTrue(ok[0]);np.testing.assert_equal(val,[[55,65,46]])
  self.assertFalse(apply(-a,rr)[1][0])
  rr[::2]*=-1;self.assertFalse(apply(a,rr)[1][0])
