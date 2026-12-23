import unittest,numpy as np
from .surface_descent import signs,project,select_votes
class SignedProgress(unittest.TestCase):
 def test_does_not_require_crossing_but_rejects_detail_damage(self):
  p=np.ones((35,35,4),'f');q=p.copy();q[...,:3]=.75
  g=np.ones((35,35,3),'f')*120;m=np.ones((35,35),bool)
  good,bad=signs(p,q,g,m,512);self.assertTrue(good[17,17]);self.assertFalse(bad[17,17])
  r=q.copy();r[17,17,:3]=.5
  g2,b2=signs(p,r,g,m,512);self.assertFalse(g2[17,17]);self.assertTrue(b2[17,17])
 def test_geometry_and_distinct_views_required(self):
  a=np.ones((3,3),bool);b=np.zeros_like(a);own=np.ones((3,3),int);own[2,2]=2;b[1,2]=1
  xy=np.array([[.25,.25],[2,2],[1,1.1],[-.1,0]])
  g,v=project(a,b,own,xy,np.ones(4));np.testing.assert_equal(g,[1,0,1,0]);np.testing.assert_equal(v,[0,0,1,0])
  self.assertFalse(select_votes(g[None],v[None]).any());np.testing.assert_equal(select_votes([g,g],[v,v]),[1,0,0,0])
