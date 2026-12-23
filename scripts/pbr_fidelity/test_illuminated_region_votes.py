import unittest
import numpy as np
from illuminated_region_votes import decide


class Votes(unittest.TestCase):
    def setUp(self):
        self.v = np.zeros((6, 2, 2, 2, 5, 3))
        self.steps = (.25, 1.)
        self.v[0, :, 1, :, :, 1] = [8, 3, 0, 16, 5]

    def test_only_observed_region_changes_and_smallest_equal_step_wins(self):
        np.testing.assert_array_equal(decide(self.v,self.steps), [-1,2,-1])

    def test_one_block_is_not_two(self):
        self.v[0, 1] = 0
        self.assertTrue((decide(self.v,self.steps) == -1).all())

    def test_dissent_vetoes_even_with_many_favorable_pixels(self):
        self.v[0] *= 100
        self.v[4, 0, 1, :, :, 1] = [4,0,1,-1,0]
        self.assertTrue((decide(self.v,self.steps) == -1).all())

    def test_null_effect_and_occlusion_never_count_as_wins(self):
        self.v.fill(0)
        self.v[:, :, :, :, 0] = 250
        self.assertTrue((decide(self.v,self.steps) == -1).all())

    def test_reject_inconsistent_counts(self):
        self.v[4, 0, 1, 0, 1, 1] = 1
        with self.assertRaises(ValueError): decide(self.v,self.steps)


class Footprint(unittest.TestCase):
    def test_partial_support_and_ambiguous_neighbors(self):
        from illuminated_region_votes import single_region_footprint
        labels = np.array([[3,3,3,3],[0,2,3,0],[0,0,0,0],[0,0,0,0]])
        changed = labels > 0
        supported = changed.copy(); supported[1,2] = False
        weights = np.array([[.4,.4,.4,.1],[.3,.3,.3,.4],[.2,.2,.2,.3],[.1,.1,.1,.2]])
        np.testing.assert_array_equal(single_region_footprint(labels,changed,supported,weights),[3,0,0,0])


class SharedResponse(unittest.TestCase):
    def test_unconfirmed_specific_excess_does_not_replace_shared(self):
        from illuminated_region_votes import decide_against_shared
        p=np.zeros((1,2,2,1,5,1)); d=p.copy()
        p[:,:,0,0,:,0]=[8,2,0,8,4]
        p[:,:,1,0,:,0]=[8,4,0,24,6]
        d[:,:,1,0,:,0]=[8,0,0,0,0]; orig=p.copy()
        choice,allow=decide_against_shared(p,d,[1.])
        self.assertEqual(choice.item(),0); self.assertFalse(allow[1].item())
        np.testing.assert_array_equal(p,orig)
        d[:,:,1,0,:,0]=[8,3,0,16,2]
        self.assertEqual(decide_against_shared(p,d,[1.])[0].item(),1)

    def test_two_indistinguishable_failures_do_not_authorize_common(self):
        from illuminated_region_votes import decide_against_shared
        v=np.zeros((1,2,2,1,5,1));v[:,:,:,:,0]=8
        self.assertEqual(decide_against_shared(v,v,[1.])[0].item(),-1)

class CameraEvidence(unittest.TestCase):
    def test_multiple_blocks_are_one_witness_and_a_dissent_is_visible(self):
        from illuminated_region_votes import camera_evidence
        p=np.zeros((3,2,1,1,5,1))
        p[0,:,0,0,:,0]=[8,3,0,9,7]
        p[2,0,0,0,:,0]=[8,0,3,-8,0]
        flags=camera_evidence(p,[1.])
        for name,expected in [('observed',[1,0,1]),('paired',[1,0,0]),('supports',[1,0,0]),('vetoes',[0,0,1])]:
            np.testing.assert_array_equal(flags[name].ravel(),expected)
        self.assertEqual(decide(p,[1.]).item(),-1)
