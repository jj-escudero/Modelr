import unittest
import numpy as np
from physical_gate.crossing_feasibility import possible_box,Feasibility
class TestCrossing(unittest.TestCase):
 def test_box_never_excludes_attainable_sample(self):
  r=np.random.default_rng(42);e=r.normal(size=(100,3))*20;J=r.normal(size=(100,3,6))*4;a=r.random((100,3));x=np.c_[a,a*r.uniform(-1,1,(100,3))]
  actual=np.abs(e+np.einsum('nck,nk->nc',J,x)).mean(1)<=18
  self.assertTrue(possible_box(e,J,18)[actual].all())
 def test_joint_witness_not_union(self):
  s=Feasibility(1,[]);e=np.full((2,3),23.);J=np.zeros((2,3,2));J[0,:,1]=8;J[1,:,1]=-8
  self.assertTrue(possible_box(e,J,18).all())
  for i in range(2):self.assertIsNotNone(s.witness(e[i],J[i]))
  self.assertIsNone(s.witness(e,J))
 def test_no_borrowing_from_safety_budget(self):
  e=np.full(3,23.);J=np.array([[-8.,0.]]*3);self.assertTrue(possible_box(e,J,18))
  self.assertIsNone(Feasibility(1,[(np.array([[1.,0.]]),np.array([.5]))]).witness(e,J))
 def test_global_extrema_prune_an_impossible_ray(self):
  from physical_gate.crossing_feasibility import possible_bounded
  s=Feasibility(1,[(np.array([[1.,0.]]),np.array([.5]))]);lo,hi=s.coordinate_bounds()
  self.assertTrue(np.allclose(lo,[0,-.5],atol=2e-6));self.assertTrue(np.allclose(hi,[.5,.5],atol=2e-6))
  self.assertFalse(possible_bounded(np.ones(3)*23,np.array([[-8.,0.]]*3),18,lo,hi))
