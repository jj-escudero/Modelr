import unittest
import numpy as np
from feasible_patch import reconcile
class FeasibleTests(unittest.TestCase):
    def test_correct_common_flanks_without_touching_unrelated_texel(self):
        C=[[1,-1,0,0],[0,1,-1,0],[0,0,1,0]]
        start=np.array([25.,10.,-5.,17.]);x,m=reconcile(C,[-4,-3,-5],[4,3,7],start,tolerance=1e-5)
        self.assertTrue(m["converged"]);self.assertEqual(x[-1],17);self.assertEqual(start[0],25)
        self.assertLess(float(np.max(np.abs(np.array(C)@x)-[4,3,7])),1e-4)
    def test_valid_is_identity_and_failed_convergence_is_reported(self):
        x,m=reconcile([[1.]],[0],[1],[.5]);self.assertEqual(x[0],.5);self.assertTrue(m["converged"])
        _,m=reconcile([[1.,-1.],[0,1.]],[0,0],[0,0],[5,4],tolerance=1e-9,max_sweeps=1)
        self.assertFalse(m["converged"])
    def test_quantization_rechecks_shared_rows(self):
        from feasible_patch import reconcile_quantized
        C=np.array([[.7,-.3,0],[0,.8,0]])
        x,m=reconcile_quantized(C,[-.5,-.4],[.5,.4],[1.55,1.51,-7])
        self.assertTrue(m['converged']);self.assertGreater(m['initial_error'],0)
        self.assertTrue((abs(C@x)<=[.5,.4]).all());self.assertEqual(x[-1],-7)
