import unittest
import numpy as np
from patch_anchors import rank_view, select_distinct_surface


class ReviewAnchors(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((96, 96))
        self.img = 255.*((x//4+y//4) % 2)
        self.flat = np.full_like(self.img, 127.)
        self.mask = np.ones_like(x, dtype=bool)
        self.pos = np.stack((x/96., y/96., np.zeros_like(y)), axis=-1)

    def test_exact_or_unobserved_is_noop(self):
        self.assertEqual(rank_view(self.img, self.img, self.mask, self.pos), [])
        self.assertEqual(rank_view(self.img, self.flat, ~self.mask, self.pos), [])

    def test_suppression_exhaustion_and_immutability(self):
        # Entire eligible region fits inside one suppression disk, even if
        # pixel (0,0) remains the strongest point in the original score map.
        old = self.mask.copy()
        q = rank_view(self.img, self.flat, self.mask, self.pos, separation_px=200)
        self.assertEqual(len(q), 1)
        self.assertEqual(q[0]["pos"], self.pos[q[0]["y"], q[0]["x"]].tolist())
        np.testing.assert_array_equal(self.mask, old)

    def test_invalid_point_and_grid(self):
        self.pos[:64] = np.nan
        q = rank_view(self.img, self.flat, self.mask, self.pos)
        self.assertTrue(q and all(a["y"] >= 64 for a in q))
        with self.assertRaises(ValueError):
            rank_view(self.img, self.flat[1:], self.mask, self.pos)

    def test_physical_duplicates_and_ties(self):
        a,b,c = [dict(score=z,pos=p) for z,p in [(5,[0,0,0]),(5,[.01,0,0]),(3,[0,1,0])]]
        self.assertEqual(select_distinct_surface([a,b,c]), [a,c])
        self.assertEqual(select_distinct_surface([a,b,c],max_count=0), [])
