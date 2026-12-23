import itertools, unittest
import numpy as np
from signed_pixel_budget import constrain

class Budgets(unittest.TestCase):
    def test_subsets_remain_feasible_without_offsetting_harm(self):
        r=np.array([0,0,0,1,1]);c=np.array([0,1,2,0,2])
        d=np.array([[8.,-2],[2.,4],[-7.,1],[1.,2],[-2.,-3]])
        low=np.array([[-1.,-4],[-3.,-4]]);high=np.array([[5.,1],[3.,5]])
        factor=np.ones(3);constrain(r,c,d,low,high,factor)
        for mask in itertools.product((0,1),repeat=3):
            y=np.zeros((2,2));np.add.at(y,r,d*(factor*mask)[c,None])
            self.assertTrue(((y>=low)&(y<=high+1e-8)).all())
        self.assertAlmostEqual(factor[0],.5)
        self.assertAlmostEqual(factor[1],.2)
        self.assertAlmostEqual(factor[2],1/7)

    def test_zero_effect_not_constrained(self):
        lim=np.ones(2);constrain(np.array([0]),np.array([0]),np.array([[0.]]),np.zeros((1,1)),np.zeros((1,1)),lim)
        np.testing.assert_array_equal(lim,[1,1])
