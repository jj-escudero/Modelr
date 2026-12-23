import unittest
import numpy as np
from .cross_camera_material import diagnose

class Pairs(unittest.TestCase):
    def test_incompatible_individual_winners_and_withheld_lamp(self):
        e=np.full((3,2,8),40.);e[0,0,1]=5;e[0,1,4]=2;e[1,:,2]=20;e[2,:,4]=10
        h=e.copy();h[2,1,4]=45;r=diagnose(e,h)
        self.assertEqual((r['separateOptima'],r['jointOptimum'],r['jointBothLamps'],r['finishOpensBothLamps']),(3,2,1,1))
        self.assertEqual(r['directions']['0']['confirmed'],2)
    def test_ties_prefer_parent_then_fewer_maps(self):
        e=np.full((2,2,8),41.);e[0,:,1:]=30
        r=diagnose(e,e);self.assertEqual(r['directions']['1']['arms'],[0,0,0,0,1,0,0,0])
    def test_invalid_fails(self):
        with self.assertRaises(ValueError):diagnose(np.ones((4,1,8)),np.ones((4,1,8)))
