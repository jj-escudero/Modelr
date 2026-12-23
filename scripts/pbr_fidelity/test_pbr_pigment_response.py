import unittest
import numpy as np
from pbr_pigment_response import pigment_step
class RenderResponse(unittest.TestCase):
    def test_constant_specular_does_not_change_requested_diffuse_gain(self):
        diffuse=np.array([[.09,.18,.27]]);specular=np.array([[.2,.3,.2]])
        step,w,align=pigment_step(diffuse*1.25+specular,diffuse+specular,diffuse*.8+specular,regularizer=1e-8)
        np.testing.assert_allclose(step,.25,atol=2e-6);np.testing.assert_allclose(align,1,atol=2e-6)
    def test_invisible_and_perpendicular_errors_cannot_request_a_colour_edit(self):
        n=np.array([[.1,.2,.3],[.4,.4,.4]]);d=np.array([[.1,.2,.3],[.3,.3,.3]])
        t=n+[[.3,.3,.3],[.04,-.04,0]]
        s,w,a=pigment_step(t,n,d);np.testing.assert_allclose(s,0,atol=1e-6);np.testing.assert_allclose(a,0,atol=1e-6);self.assertEqual(w[0],0)
    def test_dimming_and_validation(self):
        n=np.ones((2,4,3));s,_,_=pigment_step(n*0,n,n*.8);np.testing.assert_allclose(s,-.7)
        with self.assertRaises(ValueError):pigment_step(n,n,n,multiplier=1)
        with self.assertRaises(ValueError):pigment_step(n,n,np.full_like(n,np.nan))
