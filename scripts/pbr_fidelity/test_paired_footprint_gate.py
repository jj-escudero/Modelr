import unittest
import numpy as np
from paired_footprint_gate import FootprintGate


class Gate(unittest.TestCase):
    def test_conflict_abstention_tie_and_occlusion(self):
        gate=FootprintGate(4)
        ids=np.array([[0,1,-1,-1],[0,1,-1,-1],[2,2,-1,-1]])
        weights=np.tile([.5,.5,0,0],(3,1))
        gate.camera(ids,weights,[0,1,1],[9,9,3],[1,1,1])
        np.testing.assert_array_equal(gate.keep(),[1,1,0,0])
        gate.camera(np.array([[0,-1,-1,-1]]),np.array([[.25,.75,0,0]]),[0],[1],[-5])
        np.testing.assert_array_equal(gate.keep(),[0,1,0,0])

    def test_half_weight_and_disjoint_folds(self):
        gate=FootprintGate(1)
        gate.camera(np.array([[0,-1,-1,-1]]),np.array([[1.,0,0,0]]),[0],[9],[9])
        self.assertFalse(gate.keep().any())
        with self.assertRaises(ValueError):
            gate.camera(np.array([[0,-1,-1,-1]]),np.ones((1,4)),[0],[9],[9])
