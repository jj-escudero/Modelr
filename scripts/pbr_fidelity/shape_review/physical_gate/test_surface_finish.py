import unittest
import numpy as np
from .measure import srgb
from .surface_finish import independent_finish, neighbors

class SurfaceFinishTests(unittest.TestCase):
    def setUp(self):
        self.p=np.full((9,2,4,3),.15)
        self.q=self.p+.12
        self.g=srgb(self.p[:,:,0]);self.g[0]=srgb(self.q[0,:,0])
        self.adj=np.full((9,8),-1);self.adj[0]=np.arange(1,9)
    def test_test_point_can_change_but_missing_witnesses_cannot(self):
        a,b=independent_finish(self.p,self.q,self.g,self.adj)
        self.assertEqual(a.tolist(),[True]+[False]*8)
        self.assertTrue(b[0])
    def test_contradictory_neighbors_block_change(self):
        self.g[1:]=0
        a,b=independent_finish(self.p,self.q,self.g,self.adj)
        self.assertFalse(a.any());self.assertFalse(b.any())
    def test_no_self_or_duplicate_witness(self):
        for value in (0,2):
            self.adj[0,0]=value
            with self.assertRaises(ValueError):independent_finish(self.p,self.q,self.g,self.adj)
    def test_separation_required_in_both_cameras(self):
        x=np.zeros((9,3));x[:,0]=np.arange(9)*.001;n=x*0;n[:,1]=1
        s=np.zeros((9,2,2));s[:,:,0]=np.arange(9)[:,None]*4
        self.assertTrue((neighbors(x,n,np.arange(9),s,1)>=0).all())
        s[:,1]=0
        self.assertTrue((neighbors(x,n,np.arange(9),s,1)<0).all())
