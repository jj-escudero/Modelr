import unittest,numpy as np
from appearance_stable_edit import stable_edit as fit
class Stable(unittest.TestCase):
 def test_repeated_control_preserves_real_pigment(self):
  x=np.array([[[3.,-4,2],[0,0,0]]]);np.testing.assert_allclose(fit(np.stack([x]*3)),x)
 def test_opposition_or_absence_abstains(self):
  for last in ([0,0,0],[-8,-8,-8],[3,-3,0]):np.testing.assert_allclose(fit([[8,8,8],[9,9,9],last]),0,atol=1e-10)
 def test_no_new_hue_and_amplitude_bounded(self):
  v=np.array([4.,-2,1]);np.testing.assert_allclose(fit([2*v,v,5*v]),v)
 def test_permutation_nontied(self):
  x=np.array([[8,5,3],[8,6,3],[8,3,3]]);np.testing.assert_allclose(fit(x[::-1]),fit(x))
