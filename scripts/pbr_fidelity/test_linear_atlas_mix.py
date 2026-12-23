import unittest
import numpy as np
from linear_atlas_mix import mix

class Mix(unittest.TestCase):
    def test_equal_or_endpoint_is_exact_for_all_bytes(self):
        p=np.arange(256,dtype='B')[None,:,None].repeat(3,2);q=255-p
        for w,a,want in [(0,q,p),(1,q,q),(.495,p,p)]:
            np.testing.assert_array_equal(mix(p,[a],[w]),want)
    def test_linear_midgrey_and_local_support(self):
        p=np.zeros((1,2,3),'B');q=255-p
        np.testing.assert_array_equal(mix(p,[q],[np.array([[.5,0]])]),[[[188]*3,[0]*3]])
    def test_weights_in_simplex(self):
        p=np.ones((2,2,3),'B')
        with self.assertRaises(ValueError):mix(p,[p,p],[.4,.7])
        with self.assertRaises(ValueError):mix(p,[p],[np.nan])
        with self.assertRaises(ValueError):mix(p,[p],[np.ones(2)])
