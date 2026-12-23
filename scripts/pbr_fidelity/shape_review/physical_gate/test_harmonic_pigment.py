import numpy as np,unittest
from .harmonic_pigment import amplitudes
class HarmonicAmplitudes(unittest.TestCase):
 def test_bridge_veto_and_without_observation(self):
  e=np.array([[0,1],[1,2],[3,4]])
  r=amplitudes(6,e,[1,3,2],np.array([1,0,1,0,0,1],bool),np.array([0,0,1,0,0,0],bool))
  np.testing.assert_allclose(r,[1,.25,0,0,0,1])
 def test_do_not_penalize_only_positive_component(self):
  r=amplitudes(3,np.array([[0,1],[1,2]]),[3,1],np.array([1,0,0],bool),np.zeros(3,bool));np.testing.assert_allclose(r,1)
