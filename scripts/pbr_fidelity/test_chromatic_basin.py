import numpy as np,unittest
from chromatic_basin import residual
from dark_mark_response import dark_mark_residual


class Basin(unittest.TestCase):
    def setUp(self):
        y,x=np.indices((160,160));self.disk=(y-80)**2+(x-80)**2<32**2
        self.m=np.ones(self.disk.shape,bool);self.m[:5]=False
        self.parent=np.full((*y.shape,3),145,'f')

    def test_wide_colored_mark_and_no_outside_votes(self):
        guide=self.parent.copy();guide[self.disk]=[90,47,24]
        d,more=residual(self.parent,guide,self.parent,self.m)
        small=dark_mark_residual(self.parent.mean(2),guide.mean(2),self.m)
        self.assertLess(d[80,80],small[80,80]-5)
        self.assertTrue(more[80,80]);self.assertFalse(d[~self.m].any())

    def test_large_achromatic_shadow_cannot_extend(self):
        guide=self.parent.copy();guide[self.disk]*=.4
        d,extra=residual(self.parent,guide,self.parent,self.m)
        self.assertFalse(extra.any())
        self.assertFalse(residual(guide,guide,guide,self.m)[0].any())
