import unittest
import numpy as np
from surface_transition_counts import summarize


class Counts(unittest.TestCase):
    def test_noise_occlusion_and_opposite_views(self):
        regions = np.array([4,4,4,7,-1,9])
        visible = np.array([1,1,1,1,1,0], bool)
        a = np.array([14,11,20,7,np.nan,np.nan])
        b = np.array([8,10,16,14,np.nan,np.nan])
        r = summarize(regions, visible, a, b, correct=10, noise=2)
        self.assertEqual(set(r), {4,7})
        self.assertEqual(r[4], dict(visible=3, improved=2, regressed=0, tied=1,
                                   recovered=1, spoiled=0, gain_magnitude=10, loss_magnitude=0))
        self.assertEqual(r[7]['spoiled'], 1)
        reverse = summarize(regions, visible, b, a, correct=10, noise=2)
        self.assertEqual(reverse[4]['spoiled'], 1)

    def test_bad_registration(self):
        with self.assertRaises(ValueError):
            summarize([1,2], [True], [0], [1], correct=8, noise=2)
