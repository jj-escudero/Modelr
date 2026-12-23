import unittest
import numpy as np
from .measure import srgb
from .cross_view_finish import cross_predict

class CrossPredictTests(unittest.TestCase):
    def test_exact_change_vs_explainable_parent_and_reverse(self):
        p=np.full((2,2,4,3),.15);q=p+.12;g=srgb(q[:,:,0])
        p[1,:,3]=q[1,:,3]
        np.testing.assert_array_equal(cross_predict(p,q,g),[True,False])
        self.assertFalse(cross_predict(q,p,g).any())
    def test_single_camera_tie_does_not_transfer(self):
        p=np.full((1,2,4,3),.12);q=p+.12;g=srgb(q[:,:,0]);q[:,1,3]+=.4
        self.assertFalse(cross_predict(p,q,g)[0])
    def test_clipping_and_bad_input(self):
        p=np.zeros((1,2,4,3));q=p+1;g=srgb(q[:,:,0]);self.assertFalse(cross_predict(p,q,g)[0])
        with self.assertRaises(ValueError):cross_predict(p,q,g*np.nan)
