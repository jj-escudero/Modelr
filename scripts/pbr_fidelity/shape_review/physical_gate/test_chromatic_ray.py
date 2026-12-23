import unittest
import numpy as np
from .measure import srgb
from .chromatic_ray import ray_descent

class ChromaticRayTests(unittest.TestCase):
    def test_partial_gain_and_exposure_decoy(self):
        p=np.full((1,2,4,3),.15);q=p*np.array([1.3,1,.8]);g=srgb(q[:,:,0]*np.array([1.3,1,.8]))
        self.assertTrue(ray_descent(p,q,g)[0][0])
        self.assertFalse(ray_descent(p,p*1.24,g)[0][0])
        self.assertFalse(ray_descent(p,q, srgb(p[:,:,0]*1.3))[0][0])
    def test_agreeing_corners_do_not_imply_agreeing_mixtures(self):
        p=np.array([[.10,.10,.10],[.40,.10,.10]]*2)[None,None].repeat(2,axis=1)
        q=np.array([[.42,.39,.39],[.045,.01,.01]]*2)[None,None].repeat(2,axis=1)
        g=np.full((1,2,3),.1);g[:,:,0]=.8
        self.assertTrue((q[...,0]/q[...,1]>1.03*p[...,0]/p[...,1]).all())
        permit,observed=ray_descent(p,q,srgb(g));self.assertTrue(observed[0,0]);self.assertFalse(permit[0])
    def test_different_sign_across_views(self):
        p=np.full((1,2,4,3),.15);q=p*np.array([1.3,1,.8]);g=q[:,:,0].copy();g[:,1]=g[:,1,::-1]
        self.assertFalse(ray_descent(p,q,srgb(g))[0][0])
