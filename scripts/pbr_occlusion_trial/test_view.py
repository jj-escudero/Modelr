import unittest
import numpy as np
from run import correct_view

class TestView(unittest.TestCase):
    def scene(self, back, front):
        n=144; geo=np.zeros((n,n,8),np.float32);geo[:,:,5]=geo[:,:,7]=1
        geo[:,:,6]=-1.5;geo[:,70:,6]=-1
        image=np.zeros((n,n,3))+back;image[:,70:]=front
        return image,geo
    def test_constant_and_legitimate_edge_unchanged(self):
        for back,front in [(180,45),(12,194),(67,67)]:
            x,g=self.scene(back,front)
            np.testing.assert_array_equal(correct_view(x,g),x)
    def test_occlusion_in_both_brightness_directions(self):
        for back,front in [(180,45),(12,194)]:
            x,g=self.scene(back,front);x[20:125,69]=front
            out=correct_view(x,g)
            np.testing.assert_allclose(out[35:110,69],back,atol=1)
            np.testing.assert_array_equal(out[:,70:],x[:,70:])
    def test_visible_stripe_without_depth_jump_preserved(self):
        x,g=self.scene(25,190);g[:,:,6]=-1.5;x[:,55:59]=230
        np.testing.assert_array_equal(correct_view(x,g),x)

if __name__=='__main__':unittest.main()
