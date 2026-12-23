import unittest
import numpy as np
from regional_omission import cohorts,dominant
class Omission(unittest.TestCase):
    def test_adjacent_nodes_separate_without_reactivating_parent(self):
        T=np.array([[.5,.5,0,0],[0,.5,.5,0],[0,0,.5,.5]])
        group=cohorts(T,np.array([True,True,True,False]),2)
        self.assertNotEqual(group[0],group[1]);self.assertNotEqual(group[1],group[2]);self.assertEqual(group[3],-1)
    def test_mass_and_purity_measured_only_for_omitted_group(self):
        K=np.array([[.2,.7,.01],[.1,0,0],[.5,0,.5]])
        np.testing.assert_array_equal(dominant(K,np.array([True,False,True])),[0,-1,-1])
