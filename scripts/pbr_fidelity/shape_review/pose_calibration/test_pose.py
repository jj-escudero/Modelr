import unittest
import numpy as np
from .contour import Raster,rotate,select
from .creases import geometric_edges,response

class Pose(unittest.TestCase):
    def test_invalid_raster_shape_rejected_before_native_call(self):
        r=Raster.__new__(Raster)
        with self.assertRaises(ValueError):r(np.zeros((3,2)),np.array([[0,1,2]]),16)
        with self.assertRaises(ValueError):r(np.zeros((3,3)),np.array([[0,1,2**32]]),16)
        with self.assertRaises(ValueError):r(np.zeros((3,3)),np.array([[0.,1.,2.]]),16)
    def test_strict_four_fold_veto(self):
        angles=[(0,0),(0,3)];p=np.array([[[0.,0]],[[1,1]]])
        e=np.array([[2.]*8,[1.]*8])
        self.assertEqual(select(e,p,angles)[0],1)
        e[1,[1,5]]=2.1
        self.assertEqual(select(e,p,angles)[0],0)
        e[:]=2
        self.assertEqual(select(e,p,angles)[0],0)
    def test_unidentifiable_interiors(self):
        e=np.array([[4.]*8,[2.]*8,[2.05]*8]);p=np.array([[[0.,0]],[[1,0]],[[10,0]]])
        self.assertEqual(select(e,p,[(0,0),(0,3),(3,0)])[0],0)
    def test_rigid(self):
        a=np.arange(21,dtype=float).reshape(7,3)
        np.testing.assert_array_equal(rotate(a,0,0),a)
        np.testing.assert_allclose(np.linalg.norm(np.diff(a,axis=0),axis=1),np.linalg.norm(np.diff(rotate(a,17,-22),axis=0),axis=1))
    def test_only_shared_crease(self):
        p=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,0],[1,0,0],[0,0,1],[0,0,-1.]])
        f=np.array([[0,1,2],[4,3,5]])
        e,i=geometric_edges(p,f);self.assertEqual(len(e),1);self.assertEqual(set(i[0]),{0,1})
        self.assertEqual(len(geometric_edges(p,np.vstack([f,[1,0,6]]))[0]),0)
    def test_oriented_response(self):
        rgb=np.zeros((80,80,3));rgb[:,40:]=150
        x=np.tile([39.5,35],(2,3,1));a,b=response(rgb,x,np.eye(2),80)
        self.assertGreater(a,10);self.assertLess(b,0)
