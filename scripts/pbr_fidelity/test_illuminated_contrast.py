import unittest
import numpy as np
from illuminated_contrast import neutral_response

class ResponseTest(unittest.TestCase):
    def test_derivative_offset_and_unequal_channels(self):
        base=np.array([35.,90.,175.]); slopes=np.array([.5,1.,1.5])
        j,m=neutral_response(base-6*slopes,base,base+6*slopes)
        np.testing.assert_array_equal(j,slopes); self.assertTrue(m.all())
    def test_flat_inverted_clipped_and_nonfinite(self):
        _,m=neutral_response([12,18,4,0,np.nan],[12,14,9,10,5],[12,10,20,20,10])
        self.assertEqual(m.tolist(),[False,False,False,True,False])
    def test_no_broadcast_or_zero_step(self):
        with self.assertRaises(ValueError): neutral_response([0],[5,6],[12])
        with self.assertRaises(ValueError): neutral_response([0],[5],[12],step=0)
