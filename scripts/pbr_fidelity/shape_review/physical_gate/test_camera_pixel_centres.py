import unittest
from .render import capture_width_units

class CameraCentres(unittest.TestCase):
 def test_registered_points_land_on_native_centres_at_all_supported_sizes(self):
  for n in (512,768,1024,1280,1536):
   u=capture_width_units({'size':n,'rasterConvention':'swift-raster-endpoints-v1'},n)
   for ndc in (-1,-.632,0,.817,1):
    x_fit=ndc*511/2  # signed distance from optical center, in source pixels
    blender=(n-1)/2 + n*x_fit/u
    self.assertAlmostEqual(blender,(ndc+1)*(n-1)/2)
 def test_legacy_replay_preserves_original_viewport(self):
  self.assertEqual(capture_width_units({'size':768},768),512)
 def test_reject_unknown_or_stale_registration(self):
  for meta in ({'size':512},{'size':768,'rasterConvention':'unknown'},{'size':768,'rasterConvention':None}):
   with self.assertRaises(ValueError):capture_width_units(meta,768)
