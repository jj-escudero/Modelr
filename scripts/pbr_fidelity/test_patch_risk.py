import unittest
import numpy as np
from patch_risk import mix_near_witnesses, risky_pairs


class RiskTests(unittest.TestCase):
    def test_pair_is_signed_change_in_absolute_contrast(self):
        old = np.zeros(7)
        risk = risky_pairs(old, [10,10,10,10,10,17,0], old, [-18,15,18,18,np.nan,25,25],
                           [0,0,18,0,0,0,0], old, [1,1,1,0,1,1,1])
        np.testing.assert_array_equal(risk, [1,0,0,0,0,0,1])

    def test_distance_and_byte_arithmetic(self):
        a = np.full((3,3),200,dtype='uint8'); b = np.full_like(a,60)
        p = np.zeros((3,3)); p[:,0] = [0,.0085,.025]
        out,w = mix_near_witnesses(a,b,p,p[:1])
        np.testing.assert_allclose(w,[1,.5,0]); np.testing.assert_array_equal(out[:,0],[60,130,200])
        self.assertTrue((a==200).all())

    def test_no_witness_means_no_damping(self):
        a=np.array([[1,2,3]],dtype='uint8')
        out,w=mix_near_witnesses(a,a*0,a,np.empty((0,3)))
        np.testing.assert_array_equal(out,a);self.assertFalse(w.any())

    def test_reject_invalid_geometry_or_mismatched_pairs(self):
        a=np.ones((1,3))
        with self.assertRaises(ValueError): mix_near_witnesses(a,a,a,a*np.nan)
        with self.assertRaises(ValueError): risky_pairs([1],[1],[1],[1],[1],[1],[1,1])
