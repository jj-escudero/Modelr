import unittest
import numpy as np
from linear_pigment_offers import separate

class Split(unittest.TestCase):
    def test_equal_or_neutral(self):
        p=np.array([[[80,80,80],[201,4,50]]],'B');q=p.copy();q[0,0]=110
        c,v,_=separate(p,q);np.testing.assert_array_equal(c,p);np.testing.assert_array_equal(v,q)

    def test_undefined_hue_does_not_invent_color(self):
        p=np.array([[[0,0,0],[60,75,10]]],'B');q=np.array([[[20,40,60],[0,0,0]]],'B')
        c,v,r=separate(p,q);np.testing.assert_array_equal(c,p);np.testing.assert_array_equal(v[0,0],p[0,0]);np.testing.assert_array_equal(v[0,1],q[0,1])
        self.assertEqual((r['color_abstained'],r['value_abstained']),(1,1))

    def test_luminance_and_ratio_separation_after_encoding(self):
        p=np.array([[[120,100,80]]],'B');q=np.array([[[85,130,100]]],'B')
        c,v,_=separate(p,q)
        L=lambda t:((t.astype(float)/255+.055)/1.055)**2.4
        w=np.array([.2126,.7152,.0722])
        self.assertLess(float(abs((L(c)-L(p))@w).item()),.002)
        self.assertLess(np.max(abs(L(v)/L(v).sum()-L(p)/L(p).sum())),.004)
