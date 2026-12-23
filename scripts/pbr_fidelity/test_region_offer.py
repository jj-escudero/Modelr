import unittest
import numpy as np
from region_offer import bounded_offer


class Offer(unittest.TestCase):
    def test_only_new_in_support_changes_are_transferred(self):
        old=np.full((2,2,3),71,'B'); parent=old.copy();parent[:,:,0]=90
        proposal=old.copy();proposal[0,0,1]=99;proposal[0,1,1]=110
        mask=np.array([[True,False],[True,True]])
        result=bounded_offer(parent,old,proposal,mask)
        self.assertTrue(np.array_equal(result[0,0],proposal[0,0]))
        self.assertTrue(np.array_equal(result[~mask],parent[~mask]))
        self.assertTrue(np.array_equal(result[1],parent[1]))
        self.assertEqual(parent[0,0,1],71)

    def test_abstention_and_support_are_not_inferred_from_color(self):
        p=np.zeros((1,1,3),'B')
        self.assertTrue(np.array_equal(bounded_offer(p,p,p+1,np.zeros((1,1),bool)),p))
        with self.assertRaises(ValueError):bounded_offer(p,p,p,np.ones((1,1),'B'))


class OldBranch(unittest.TestCase):
    def test_stronger_prior_or_conflict_is_never_reverted(self):
        from region_offer import monotone_neutral_offer
        old=np.full((1,5,3),100,'B');p=old.copy();p[:,:4]=90
        q=np.repeat(np.array([[[99],[88],[106],[100],[108]]],'B'),3,axis=-1)
        got=monotone_neutral_offer(p,old,q,np.ones((1,5),bool))
        np.testing.assert_array_equal(got[0,:,0], [90,88,90,90,108])

    def test_abstain_on_chromatic_overlap_but_preserve_fresh_paint(self):
        from region_offer import monotone_neutral_offer
        old=np.zeros((1,2,3),'B');p=old.copy();p[0,0,0]=2
        q=old.copy();q[:,:,1]=5
        got=monotone_neutral_offer(p,old,q,np.ones((1,2),bool))
        np.testing.assert_array_equal(got[0,0], p[0,0])
        np.testing.assert_array_equal(got[0,1], q[0,1])
