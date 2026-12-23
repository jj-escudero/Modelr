import numpy as np,unittest
from .inverse_incident_response import invert,forward,LEVELS
from .measure import srgb
class PairedResponse(unittest.TestCase):
 def test_colored_pigment_recovered_from_two_distinct_lit_views(self):
  rng=np.random.default_rng(42);offset=rng.uniform(.005,.04,(60,2,1,3));slope=rng.uniform(.13,.75,(60,2,1,3))
  c=offset+slope*LEVELS[None,None,:,None];p=rng.uniform(.02,.98,(60,3))
  est,r,v=invert(c,srgb(forward(c,p)));np.testing.assert_allclose(est,p,atol=2e-6);self.assertLess(r.max(),1e-4);self.assertTrue(v.all())
 def test_clipped_and_no_contrast_are_not_material_evidence(self):
  c=np.full((2,2,3,3),.25);g=np.full((2,2,3),120.);g[1,0,0]=255
  self.assertFalse(invert(c,g)[2].any())
  with self.assertRaises(ValueError):invert(c[:,:1],g[:,:1])
