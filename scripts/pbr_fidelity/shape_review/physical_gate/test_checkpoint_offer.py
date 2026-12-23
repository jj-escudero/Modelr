import unittest
import numpy as np
from .checkpoint_offer import on_shared_material

class Checkpoints(unittest.TestCase):
    def test_conflict_in_finish_color_and_wrap(self):
        a=np.full((10,12,3),100,np.uint8);f=a.copy();p=a+10;b=a.copy();b[4,4]=90;m=f.copy();m[0,0,1]=99
        q,locked=on_shared_material(b,m,a,f,p)
        np.testing.assert_array_equal(q[locked],b[locked]);np.testing.assert_array_equal(q[~locked],p[~locked])
        self.assertTrue(locked[5,5] and locked[-1,-1]);self.assertEqual(locked.sum(),18)
    def test_no_conflict_and_no_shape_coercion(self):
        a=np.zeros((4,5,3),np.uint8);q,m=on_shared_material(a,a,a,a,a+3)
        self.assertFalse(m.any());self.assertTrue((q==3).all())
        with self.assertRaises(ValueError):on_shared_material(a,a,a,a,a[0])
