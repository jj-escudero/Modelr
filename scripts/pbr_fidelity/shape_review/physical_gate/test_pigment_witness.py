import unittest
import numpy as np
from .measure import srgb
from .pigment_witness import separated_pigment

class PigmentWitnessTests(unittest.TestCase):
    def test_tinted_surface_vs_variable_grey_finish(self):
        p=np.zeros((1,2,4,3))+np.array([.15,.22,.33,.41])[None,None,:,None]
        q=p+np.array([.10,-.06,.02]);g=srgb(q[:,:,1])
        yes,w=separated_pigment(p,q,g)
        self.assertTrue(yes[0]);self.assertTrue(w[0,3]) # R-G
        self.assertFalse(separated_pigment(q,p,g)[0][0])
    def test_shared_finish_and_both_photographs_required(self):
        p=np.zeros((1,2,4,3))+np.array([.15,.22,.33,.41])[None,None,:,None]
        q=p+np.array([.10,-.06,.02]);g=srgb(q[:,:,1]);g[:,1]=srgb(q[:,1,3])
        self.assertFalse(separated_pigment(p,q,g)[0][0])
        g[:,1]=srgb(p[:,1,1]);self.assertFalse(separated_pigment(p,q,g)[0][0])
    def test_clip_abstention(self):
        p=np.full((1,2,4,3),.15);q=p+.2;g=srgb(q[:,:,0]);g[:,0,0]=255
        yes,w=separated_pigment(p,q,g);self.assertFalse(yes.any() or w.any())
