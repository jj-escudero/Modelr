import unittest
import numpy as np
from .surface_gain import fit,raster,apply_gain

class SurfaceGain(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[0,0,0],[1,0,0],[0,1,0],[0,1,0],[1,0,0],[1,1,0.]])
        self.n=np.tile([0,0,1.],(6,1));self.f=np.arange(6).reshape(2,3)
        self.uv=np.array([[.01,.01],[.45,.01],[.01,.9],[.54,.9],[.98,.01],[.98,.9]])
        self.a=np.full((64,64,3),120,'B');self.q=self.a.copy();self.q[:,:32]=160;self.m=self.a.copy()
    def solve(self):
        return fit(self.p,self.n,self.uv,self.f,self.a,self.q,self.m)
    def test_identity_no_new_marks(self):
        self.q=self.a.copy();g,info=self.solve()
        np.testing.assert_array_equal(g,np.zeros((2,3,3)));im,cover=raster(self.uv,self.f,g,self.a)
        np.testing.assert_array_equal(im,self.a);self.assertTrue(cover.any())
    def test_welds_uv_seam_but_not_crease_or_material_boundary(self):
        g,info=self.solve();self.assertEqual(info['passableEdges'],1)
        np.testing.assert_allclose(g[0,1],g[1,1]);np.testing.assert_allclose(g[0,2],g[1,0]);self.assertGreater(g[1,1,0],.1)
        self.m[:,32:,1]=0;g,info=self.solve();self.assertEqual(info['passableEdges'],0);np.testing.assert_array_equal(g[1],0)
        self.m[:]=120;self.n[3:]=[0,1,0];g,info=self.solve();self.assertEqual(info['passableEdges'],0);np.testing.assert_array_equal(g[1],0)
    def test_overlapping_incompatible_charts_abstain(self):
        uv=np.tile(self.uv[:3],(2,1));g=np.repeat([np.zeros((3,3)),np.ones((3,3))*.4],1,axis=0)
        im,mask=raster(uv,self.f,g,self.a);self.assertFalse(mask.any());np.testing.assert_array_equal(im,self.a)
    def test_equivariance_to_mesh_scale_and_brightness_order(self):
        a,_=self.solve();self.p=11*self.p+4;b,_=self.solve();np.testing.assert_allclose(a,b)
        ramp=np.arange(256,dtype='B');x=apply_gain(ramp,np.log(.85)).astype(int)
        self.assertTrue((np.diff(x)>=0).all());np.testing.assert_array_equal(apply_gain(ramp,0),ramp)
