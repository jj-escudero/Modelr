import unittest
import numpy as np
from .repeated_guides import residual_offer,visibility_class


class RepeatedTests(unittest.TestCase):
    def test_seed_baseline_or_guide_order_does_not_create_pigment(self):
        a,b,c,d=[np.array(x,np.uint8) for x in ([7,160,40],[29,120,40],[103,80,170],[125,40,170])]
        np.testing.assert_array_equal(residual_offer(a,b,c,d),b)
        np.testing.assert_array_equal(residual_offer(a,a,c,d),a)
        np.testing.assert_array_equal(residual_offer(a,b,c,c),a)
    def test_clip_sign_and_no_extrapolation(self):
        a,b,c,d=[np.array(x,np.uint8) for x in ([0,255,90],[255,0,45],[100,10,122],[210,1,132])]
        np.testing.assert_array_equal(residual_offer(a,b,c,d),[110,246,90])
        np.testing.assert_array_equal(residual_offer(a,b,c,d).astype(int)-a,
                                      residual_offer(c,d,a,b).astype(int)-c)
        with self.assertRaises(ValueError):residual_offer(a,b,c,d[:2])
    def test_visibility_classes(self):
        x=np.array([[0,1,0,1],[0,0,0,1]],bool);y=np.array([[0,0,1,1]],bool)
        np.testing.assert_array_equal(visibility_class(x,y),[0,1,2,3])
        with self.assertRaises(ValueError):visibility_class(x,y[0])
