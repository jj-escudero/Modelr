import unittest
import numpy as np
from physical_gate.optical_mixture import regional_fit,bounded_l1_drift
class LargeDrift(unittest.TestCase):
 def test_repeated_observations_same_optimum_as_exact_epigraph(self):
  r=np.random.default_rng(42);n=4;M=r.normal(size=(64,2*n))
  # Multiple coupled hard bounds. Same original problem after repeating rows.
  A=r.normal(size=(40,2*n));b=r.uniform(.5,2.,40);sec=[(A,b)]
  small=regional_fit(n,sec,M);large=regional_fit(n,sec,np.tile(M,(48,1)))
  self.assertLessEqual(np.max(A@large-b),2e-6)
  self.assertAlmostEqual(large[:n].sum(),small[:n].sum(),places=6)
  self.assertAlmostEqual(np.abs(M@large).mean(),np.abs(M@small).mean(),places=6)
 def test_large_flat_drift_keeps_feasible_amplitude(self):
  M=np.zeros((2050,4));x=regional_fit(2,[],M)
  np.testing.assert_allclose(x[:2],[1,1]);self.assertTrue((abs(x[2:])<=1).all())
