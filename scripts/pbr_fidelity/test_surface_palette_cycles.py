import unittest
import numpy as np
from surface_palette_cycles import confirmed_cycles
class Palette(unittest.TestCase):
    def test_three_cycle_not_just_complementary_pair(self):
        t=np.array([[0,4,-2],[-2,0,4],[4,-2,0]])
        p,s=confirmed_cycles(t,t,np.ones(t.shape,bool))
        np.testing.assert_array_equal(p,[1,2,0]);self.assertEqual(s,[3])
    def test_single_failed_receiver_rejects_entire_cycle(self):
        t=np.array([[0,8],[4,0]]);c=t.copy();c[1,0]=-1
        p,s=confirmed_cycles(t,c,np.ones(t.shape,bool));self.assertFalse(s);np.testing.assert_array_equal(p,[0,1])
    def test_source_disconnected(self):
        t=np.array([[0,8],[4,0]])
        p,_=confirmed_cycles(t,t,np.eye(2,dtype=bool));np.testing.assert_array_equal(p,[0,1])
