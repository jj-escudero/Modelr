import unittest,numpy as np
from .selection import footprint_bounds
class TapBounds(unittest.TestCase):
 def test_exact_support_with_shared_boundary_pixels(self):
  rng=np.random.default_rng(952);own=rng.integers(-1,37,size=(83,65,4));w=rng.random(own.shape);w[w<.85]=0
  own[0,0,3]=37;w[0,0,3]=np.nextafter(0.,1.);own[-1,-1,2]=37;w[-1,-1,2]=1.
  boxes=footprint_bounds(own,w,39)
  for i,b in enumerate(boxes):
   y,x=np.where(((own==i)*w).sum(2)>0)
   if len(y):self.assertEqual(tuple(b),(y.min(),y.max(),x.min(),x.max()))
   else:self.assertLess(b[1],0)
 def test_invalid_negative_weights_fail_closed(self):
  with self.assertRaises(ValueError):footprint_bounds(np.zeros((1,1,1),'i'),-np.ones((1,1,1)),2)
