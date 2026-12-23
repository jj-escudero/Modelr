import unittest
import numpy as np
from signed_patch_budget import limit_steps

class SignedBudget(unittest.TestCase):
    def test_saturated_positive_preserves_opposite_and_unrelated(self):
        g=limit_steps([[0,1]],[[8,-2]],[-10],[2],3)
        np.testing.assert_allclose(g,[.5,1,1])

    def test_overlapping_constraints_and_fallback(self):
        r=np.array([[0,1],[1,2],[0,2],[0,0]]);a=np.array([[8,-4],[-8,4],[-3,5],[2,2]])
        lo=np.array([-2,-1,-1,-2]);hi=np.array([1,1,2,1])
        for passes in (0,1,32):
            g=limit_steps(r,a,lo,hi,3,max_passes=passes);s=(g[r]*a).sum(1)
            self.assertTrue(((s>=lo-1e-5)&(s<=hi+1e-5)).all())

    def test_infeasible_and_empty(self):
        with self.assertRaises(ValueError):limit_steps([[0]],[[1]],[1],[2],1)
        np.testing.assert_equal(limit_steps(np.empty((0,2),int),np.empty((0,2)),[],[],2),[1,1])
