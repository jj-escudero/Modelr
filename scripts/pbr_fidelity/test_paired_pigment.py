import unittest
import numpy as np
from paired_pigment import backed_band

class BandTest(unittest.TestCase):
    def test_signed_and_limited_by_observed_response(self):
        y=backed_band([4,-8,3,7],[9,-5,-2,7],[1,-10,9,-3],[.5,2.,1.,1.])
        np.testing.assert_array_equal(y,[2,-5,0,0])
    def test_common_drift_cancels(self):
        x=np.array([5,-2]);y=np.array([6,-4]);drift=np.array([-80,28])
        args=(y-x,[8,-8],[6,-6],[1,1])
        np.testing.assert_array_equal(backed_band(*args),backed_band((y+drift)-(x+drift),*args[1:]))
    def test_unobservable_or_no_condition(self):
        np.testing.assert_array_equal(backed_band([2,-2,0],[4,-4,4],[5,-5,3],[0,-1,1]), [0,0,0])
    def test_shape_and_nonfinite(self):
        with self.assertRaises(ValueError): backed_band(3,[2],[4],[1])
        with self.assertRaises(ValueError): backed_band([2],[2],[np.nan],[1])
