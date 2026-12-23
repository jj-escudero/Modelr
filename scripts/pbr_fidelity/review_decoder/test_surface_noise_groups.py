import json
import unittest
import numpy as np
from surface_noise_groups import groups

class SurfaceCells(unittest.TestCase):
    def test_no_chain_drift_and_no_second_cell_from_a_view(self):
        points=np.zeros((12289,3));n=np.zeros_like(points);valid=np.zeros(len(n),bool);r=np.full(len(n),1.)
        ids=[0,1,4096,8192,12288];valid[ids]=True;n[ids,2]=1;points[ids,0]=[0,.05,.22,.35,1.15]
        g=groups(points,n,valid,r);self.assertGreaterEqual(sum(map(len,g)),3);json.dumps(g)
        found=sum(g,[]);self.assertEqual(len(set(found)),len(found))
        for cells in g:
            self.assertEqual(len(set(np.array(cells)//4096)),len(cells))
            self.assertLess(float(np.ptp(points[cells,0])),1.)
    def test_opposite_normals_do_not_share_noise(self):
        p=np.zeros((4097,3));n=p.copy();v=np.zeros(len(p),bool);v[[0,-1]]=True;n[0,2]=1;n[-1,2]=-1
        self.assertEqual(groups(p,n,v,np.ones(len(p))),[])
    def test_coupled_channels_have_unit_variance_not_unit_sum(self):
        for size in range(2,7):
            mixing=(np.eye(size)+np.ones((size,size)))/np.sqrt(size+3)
            cov=mixing@mixing.T
            np.testing.assert_allclose(np.diag(cov),1)
            self.assertTrue(np.all(cov[np.tril_indices(size,-1)]>.7))
