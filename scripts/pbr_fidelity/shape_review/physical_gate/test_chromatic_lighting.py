import unittest
import numpy as np
from .chromatic_lighting import estimate,light_record
from .stationary_calibration import NAMES
from .measure import srgb
class ColoredLamps(unittest.TestCase):
 def test_actual_spectra_recovered_without_texture_free_parameters(self):
  rng=np.random.default_rng(311);P=rng.uniform(.005,.09,(600,3,7));C=rng.uniform(.05,1,(7,3));g=srgb(np.einsum('icb,bc->ic',P,C))
  Q=estimate(P,g);np.testing.assert_allclose(Q,C,atol=.008)
  C[0]=0;r=light_record(C);self.assertEqual(r['colorLineal'][NAMES[0]],[1,1,1])
  for c,k in zip(C,NAMES):np.testing.assert_allclose(np.array(r['colorLineal'][k])*r['luces'][k],c)
 def test_invalid_is_not_a_white_light_fallback(self):
  for bad in (np.ones((7,1)),np.full((7,3),-1),np.full((7,3),np.nan)):
   with self.assertRaises(ValueError):light_record(bad)
 def test_model_selection_retains_neutral_without_consistent_independent_support(self):
  from .chromatic_lighting import select_spectrum
  yx=np.stack(np.meshgrid(np.arange(16)*16,np.arange(16)*16),-1).reshape(-1,2)
  rng=np.random.default_rng(92);p=rng.uniform(.005,.12,(256,3,7));w=rng.uniform(.1,.8,7)
  self.assertEqual(select_spectrum(p,srgb(p@w),yx)[0],'shared-white')
  c=np.zeros((7,3));c[0]=[.45,.6,.35];c[3]=[2.4,.8,.25]
  self.assertEqual(select_spectrum(p,srgb(np.einsum('icb,bc->ic',p,c)),yx)[0],'separable-RGB')
  self.assertEqual(select_spectrum(p[:40],srgb(p@w)[:40],yx[:40])[0],'shared-white')
