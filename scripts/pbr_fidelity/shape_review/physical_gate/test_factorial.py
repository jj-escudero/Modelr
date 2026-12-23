import unittest
import numpy as np
from .factorial import changes,explain

class Cube(unittest.TestCase):
    def test_interactions_not_channel_order(self):
        v=np.array([50-3*bool(i&4)-5*bool(i&2)-12*((i&3)==3) for i in range(8)])
        h=changes(v)
        np.testing.assert_array_equal(h,[50,0,-5,-12,-3,0,0,0])
        x=explain(v[:,None],np.zeros((8,1,3)))
        self.assertEqual([x['contribution'][k]['mean'] for k in ('albedo','roughness','metalness')],[3,11,6])
    def test_oracle_not_the_full_material(self):
        e=np.full((8,3),32.);e[0,2]=4;e[1,0]=2;e[7,1]=4
        r=explain(e,np.zeros((8,3,3)));self.assertEqual((r['fixedByAny'],r['fixedByFull'],r['fullLoses'],r['onlyWhenFinishAvailable']),(2,1,1,2))
    def test_near_boundary_inclusive_and_far_strict(self):
        e=np.full((8,3),23.);e[0]=[23,22,18];e[4]=[18,18,23];e[7]=[18,18,23]
        row=explain(e,np.zeros((8,3,3)));self.assertEqual((row['fixedByAlbedo'],row['fullLoses'],row['originallyWrong']),(1,1,1))
    def test_missing_arm_rejected(self):
        with self.assertRaises(ValueError):changes(np.zeros(7))
