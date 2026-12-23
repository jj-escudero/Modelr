import unittest
import numpy as np
from fit_shared_uv import fit
class SharedAtlasTests(unittest.TestCase):
    def test_two_views_recover_shared_texels_not_their_average(self):
        rows=np.array([[0,1,1,0],[0,1,0,1]])
        w=np.array([[.75,.25,0,0],[.25,.25,0,.5]])
        actual=fit(rows,w,[6,-2],[1,1],3,damp=.001)
        np.testing.assert_allclose(actual,[10,-6,0],atol=.001)
    def test_zero_confidence_does_not_change_the_atlas(self):
        rows=np.array([[0,0,0,0]])
        np.testing.assert_equal(fit(rows,[[.25]*4],[80],[0],1),[0])
    def test_missing_corner_must_not_wrap(self):
        with self.assertRaises(ValueError):fit(np.array([[-1,0,0,0]]),[[.25]*4],[0],[1],1)
