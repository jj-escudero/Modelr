import unittest
import numpy as np
from surface_gain_budget import solve

class Budget(unittest.TestCase):
    def test_smooth_shared_fraction_and_coupled_sides(self):
        T=np.array([[1,0],[.5,.5],[0,1]]);C=np.array([[1,0,0],[0,1,-1]])
        d,r=solve(C,[0,-2],[2,2],[8,8,8],T,batch=1)
        np.testing.assert_allclose(d,[2,4,6],atol=1e-6)
        self.assertTrue(r['converged'])
    def test_nonbinding_and_parent_feasible(self):
        for hi,want in [(10,[3,7]),(0,[0,0])]:
            np.testing.assert_allclose(solve([[1,1]],[0],[hi],[3,7],np.eye(2))[0],want)
    def test_invalid_basis_rejected(self):
        with self.assertRaises(ValueError):solve([[1]],[-1],[1],[2],[[.8]])
