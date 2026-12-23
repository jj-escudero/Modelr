import unittest
import numpy as np
from calibrated_view_fusion import confidence, incidence, relative_weights
class FusionTests(unittest.TestCase):
    def test_incidence_is_independent_of_camera_scale_and_sign(self):
        normals=[[0,0,-2],[1,0,0],[0,0,0],[np.nan,1,1]]
        np.testing.assert_equal(incidence(normals,[[3,0,0],[0,-4,0]]),[1,0,0,0])
        with self.assertRaises(ValueError):incidence(normals,[[1,0,0],[2,0,0]])
    def test_agreement_does_not_override_obliqueness(self):
        w=confidence([10,10,10],[2,12,2],[1,1,0])
        self.assertGreater(w[0],w[1]);self.assertEqual(w[2],0)
    def test_only_shared_texels_compete_and_permutation_is_inert(self):
        rows=np.array([[0,1],[0,1],[2,3]]);b=np.ones((3,2))*.5;s=np.array([.8,.4,.4])
        expected=[.8,.1,.4];np.testing.assert_allclose(relative_weights(rows,b,s),expected)
        np.testing.assert_allclose(relative_weights(rows[::-1],b[::-1],s[::-1]),expected[::-1])
