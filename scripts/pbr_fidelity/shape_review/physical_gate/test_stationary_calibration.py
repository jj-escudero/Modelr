import unittest
import numpy as np
from .stationary_calibration import anchors,fit,NAMES
from .measure import srgb
class StationaryTests(unittest.TestCase):
 def test_anchor_rays_do_not_use_missing_geometry(self):
  n=48;yy,xx=np.indices((n,n));uv=np.zeros((n,n,4),'f');uv[...,0]=(xx+.5)/n;uv[...,1]=(yy+.5)/n;uv[7:41,5:39,3]=1
  sel,keep=anchors(np.ones((n,n),bool),uv,(n,n))
  self.assertGreater(sel.sum(),1);self.assertFalse(np.any(sel&(uv[...,3]==0)));self.assertFalse(np.any(sel&~keep))
  self.assertTrue(np.all(keep[sel]));self.assertFalse(keep.all())
 def test_fit_nonnegative_power_uses_real_basis(self):
  rng=np.random.default_rng(413);P=rng.uniform(.005,.08,(280,3,len(NAMES)));co=np.array([.3,1,.4,.7,.2,.1,.33])
  g=srgb(P@co);estimate=fit(P,g);self.assertTrue((estimate>=0).all());np.testing.assert_allclose(estimate,co,atol=.006)
  with self.assertRaises(ValueError):fit(P[:49],g[:49])
