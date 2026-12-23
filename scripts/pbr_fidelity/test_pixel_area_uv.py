import unittest
import numpy as np
from pixel_area_uv import taps, texel_centers


class Area(unittest.TestCase):
    def test_normalized_center_rectangular_atlas(self):
        np.testing.assert_array_equal(
            texel_centers([[.3125, .375], [0, 1]], (4,8)),
            [[2,1], [-.5,3.5]])

    def test_constant_and_linear(self):
        xy=np.array([[3.1,3.8],[5.4,6.1]])
        du=np.array([[2.,.5],[-.2,1.3]]); dv=du[:,::-1]
        y,x=np.indices((12,12));im=5*x+3*y
        for n in (1,4,8):
            mass=np.zeros(2);val=mass.copy()
            for q,w in taps(xy,du,dv,im.shape,samples=n):
                mass+=w.sum(1);val+=(im.ravel()[q]*w).sum(1)
            np.testing.assert_allclose(mass,1.)
            np.testing.assert_allclose(val,5*xy[:,0]+3*xy[:,1])

    def test_large_footprint_sees_neighbor_missing_from_center(self):
        im=np.zeros((11,11));im[5,7]=1
        def value(n):
            return sum((im.ravel()[i]*w).sum() for i,w in taps([[5,5]],[[4,0]],[[0,0]],im.shape,samples=n))
        self.assertEqual(value(1),0)
        self.assertGreater(value(4),0)
