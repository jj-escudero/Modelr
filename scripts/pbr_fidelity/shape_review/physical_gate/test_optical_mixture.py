import unittest,numpy as np
from physical_gate.optical_mixture import l1_halfspaces,regional_fit
class Optical(unittest.TestCase):
 def test_brightness_is_not_copied_and_masks_do_not_outvote_guard(self):
  # Three channels of a protected sample. One neural region raises its
  # brightness; a real neutral actuator can cancel it. The second region
  # changes a protected edge in opponent channels; brightness cannot undo it.
  e=np.zeros((2,3));J=np.zeros((2,3,4));J[0,:,0]=4;J[0,:,2]=4;J[1,:,1]=[6,-6,0];J[1,:,3]=2
  rows=l1_halfspaces(e,J,np.ones(2,bool),1)
  x=regional_fit(2,rows,J.mean(1));self.assertAlmostEqual(x[0],1);self.assertAlmostEqual(x[1],.25);self.assertAlmostEqual(x[2],-1);self.assertAlmostEqual(x[3],0)
  self.assertLessEqual(np.abs(np.einsum('nck,k->nc',J,x)+e).mean(1).max(),1+1e-8)
 def test_inequalities_match_exact_rgb_error_and_exclude_occlusion(self):
  rng=np.random.default_rng(42);e=rng.normal(size=(11,3));D=rng.normal(size=(11,3,4));vis=np.arange(11)%3!=0;e[~vis]=np.nan
  rows=l1_halfspaces(e,D,vis,.3)
  for _ in range(100):
   x=rng.uniform(-1,1,4);ok=all((A@x<=b+1e-6).all() for A,b in rows);ref=np.all(np.abs(e[vis]+D[vis]@x).sum(1)<=np.abs(e[vis]).sum(1)+.9+1e-6);self.assertEqual(ok,ref)
  D[1]=np.nan
  with self.assertRaises(ValueError):l1_halfspaces(e,D,vis,.3)
