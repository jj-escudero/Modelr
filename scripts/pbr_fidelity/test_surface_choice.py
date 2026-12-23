import unittest,numpy as np
from surface_choice import labels
class Cut(unittest.TestCase):
 def test_coupled_labels(self):
  eq=np.testing.assert_array_equal
  gain=np.array([9.,-5.,-20.]);l=np.array([0,1]);r=l+1
  eq(labels(gain,l,r,np.array([1.,1.])),[True,False,False])
  eq(labels(gain,l,r,np.array([8.,1.])),[True,True,False])
 def test_no_evidence(self):
  z=np.array([],int);self.assertFalse(labels(np.zeros(4),z,z,z).any())
