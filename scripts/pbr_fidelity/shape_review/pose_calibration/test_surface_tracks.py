import unittest
import numpy as np
from .surface_tracks import map_points,pick,ZERO,DELTA
class Tracks(unittest.TestCase):
 def test_barycentric_never_uses_vertex_nearest(self):
  p=np.array([[0,0,0],[6,0,1],[0,6,2.]])
  got=map_points(np.array([0]),np.array([[.25,.25,.5]]),np.array([[0,1,2]]),p)
  np.testing.assert_allclose(got,[[1.5,3,1.25]])
 def test_ties_constant_and_moved_unique(self):
  r=np.random.default_rng(108);a=r.normal(100,30,(5,25,3));b=r.normal(90,17,(len(DELTA),5,25,3));m=np.ones((5,25),bool);b[0]=a*1.35+30
  np.testing.assert_array_equal(pick(a,b,m),0);b[ZERO]=b[0]
  np.testing.assert_array_equal(pick(a,b,m),-1)
  b[:]=22;np.testing.assert_array_equal(pick(a,b,m),-1)
 def test_held_fold_or_visibility_contradiction(self):
  from .surface_tracks import FOLD
  r=np.random.default_rng(101);a=r.normal(70,20,(1,25,3));b=r.normal(35,12,(9,1,25,3));b[2,:,FOLD==0,:]=a[:,FOLD==0,:].transpose(1,0,2);b[4,:,FOLD==1,:]=a[:,FOLD==1,:].transpose(1,0,2)
  np.testing.assert_array_equal(pick(a,b,np.ones((1,25),bool)),-1)
