import unittest
import numpy as np
from .inverse_paint_features import features

class Inverse(unittest.TestCase):
    def test_equivariance(self):
        r=np.random.default_rng(42);a=[r.uniform(0,255,(11,2,3)) for _ in range(3)];base=features(*a)
        np.testing.assert_array_equal(features(*[v[:,::-1] for v in a]),base)
        ix=[2,0,1];np.testing.assert_allclose(features(*[v[:,:,ix] for v in a]),base[:,ix],atol=2e-6)
    def test_missing_camera_rejected(self):
        with self.assertRaises(ValueError):features(*[np.ones((2,1,3))]*3)

class Exposure(unittest.TestCase):
    def test_independent_view_exposures_and_noop(self):
        from .exposure_free_inverse import exposure_free
        r=np.random.default_rng(16);a=r.uniform(0,255,(13,2,3));b,o=[r.uniform(.01,.25,(13,2,3)) for _ in range(2)]
        x,m=exposure_free(a,b,o);y,n=exposure_free(a,b*np.array([1.51,.64])[None,:,None],o*np.array([.76,1.8])[None,:,None])
        np.testing.assert_allclose(x,y,atol=2e-6);np.testing.assert_array_equal(m,n)
        self.assertFalse(exposure_free(a,b,b*np.array([1.4,.8])[None,:,None])[1].any())
    def test_black_refuses(self):
        from .exposure_free_inverse import exposure_free
        a=np.ones((2,2,3));self.assertFalse(exposure_free(a,np.zeros_like(a),a)[1].any())
