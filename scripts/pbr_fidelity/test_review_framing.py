import unittest
import numpy as np
from review_framing import visible_mass, plan
class Framing(unittest.TestCase):
    def test_invisible_not_a_vote(self):
        uv=np.array([[[0.,0.],[1,1],[.5,.5],[1.1,0],[np.nan,1]]])
        m=visible_mass([[0,2],[4,6]],uv,[[1,0,1,1,1]])
        np.testing.assert_array_equal(m,[[0,0,3,0,0]])

    def test_border_and_disjoint_accounting(self):
        m=np.zeros((8,13));m[0,0]=30;m[-1,-1]=5;m[4,4]=2
        r=plan(m,[(0,0,2,2)],3,1)
        self.assertEqual(r['tiles'],[dict(rect=(10,5,13,8),mass=5)])
        self.assertEqual((r['total'],r['outside_previous'],r['remaining']),(37,7,2))
        r=plan(m,[(0,0,2,2)],3,7)
        self.assertEqual(sum(t['mass'] for t in r['tiles']),7)
        self.assertEqual(m.sum(),37)

    def test_no_duplicate_when_nothing_visible(self):
        self.assertEqual(plan(np.zeros((3,4)))['tiles'],[])
        self.assertEqual(plan(np.ones((3,4)),[(0,0,4,3)])['tiles'],[])
