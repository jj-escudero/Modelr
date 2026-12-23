import unittest
from itertools import product
import numpy as np
from scipy.optimize import linprog
from physical_gate.pigment_simplex import oracle
class Simplex(unittest.TestCase):
 def test_matches_independent_lp_even_on_degenerate_lines(self):
  r=np.random.default_rng(16);a=r.normal(size=(64,3));b=r.normal(size=(64,3));e=r.normal(size=(64,3));a[:3]=0;b[3:9]=1.25*a[3:9]
  alone,score,xy=oracle(e,a,b);np.testing.assert_allclose(score,np.abs(e+a*xy[:,:1]+b*xy[:,1:]).mean(-1))
  assert np.all(alone+1e-10>=score)
  corners=np.array(list(product((-1,1),repeat=3)))
  for i in range(len(e)):
   H=np.r_[np.c_[corners@a[i],corners@b[i],-np.ones(8)],[[1,1,0]]]; h=np.r_[-corners@e[i],1]
   f=linprog([0,0,1],A_ub=H,b_ub=h,bounds=[(0,None)]*3);self.assertAlmostEqual(f.fun/3,score[i])
