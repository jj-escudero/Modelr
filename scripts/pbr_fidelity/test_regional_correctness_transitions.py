import unittest
import numpy as np
from regional_correctness_transitions import classify


class Crossings(unittest.TestCase):
    def test_partition(self):
        a=[21,6,40,2,9,7,np.nan];b=[8,18,16,6,8,11,np.inf]
        r=classify(a,b,10,1,np.arange(7)<6)
        self.assertEqual([np.flatnonzero(r[k]).tolist() for k in
            ('wrong_to_right','right_to_wrong','stayed_wrong','stayed_right','ambiguous')],
            [[0],[1],[2],[3,4],[5]])
        np.testing.assert_array_equal(sum(x.astype(int) for k,x in r.items() if k!='visible'),r['visible'])

    def test_boundary_and_invalid(self):
        r=classify([10,10.01],[10,10],10,0,np.ones(2,bool))
        self.assertEqual(r['wrong_to_right'].tolist(),[False,True])
        with self.assertRaises(ValueError):classify([np.nan],[5],10,0,np.ones(1,bool))
