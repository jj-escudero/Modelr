import unittest,numpy as np
from plan_surface_references import camera,grid_scores
class Geometry(unittest.TestCase):
 def setUp(self):
  n=64;y,x=np.indices((n,n));z=.02*((x-n/2)/n)**2
  a=np.zeros((n,n,8),'f4');a[...,:3]=np.stack([x/n,y/n,z],2);a[...,5]=1;a[...,6]=z-1.4;a[...,7]=1
  self.a=a;self.src=camera(a,np.ones((n,n)));self.geom=(a[...,:3],a[...,3:6],a[...,7]>0)
 def test_anchored_pooling(self):
  off={**self.src,'inside':np.zeros_like(self.src['inside'])};g=16;r=8*g+8
  idx,w,c=grid_scores(self.geom,{'front':off,'back':self.src},['front','back'],g)
  self.assertGreater(c[r],0);self.assertEqual(idx[r,0],g*g+4*(g//2)+4);self.assertAlmostEqual(w[r,0],1)
  idx,w,c=grid_scores(self.geom,{'back':self.src,'front':off},['back','front'],g)
  self.assertEqual(idx[r,0],r)
 def test_hidden_surface_and_background_fall_back(self):
  shifted=self.a[...,:3].copy();shifted[...,2]+=.04
  for geom in [(shifted,self.geom[1],self.geom[2]),(self.geom[0],self.geom[1],np.zeros_like(self.geom[2]))]:
   ix,w,c=grid_scores(geom,{'front':self.src},['front'],16)
   self.assertEqual(int((c>0).sum()),0);self.assertFalse(ix.any());self.assertFalse(w.any())
 def test_planar_and_absent_guides_do_not_break_other_views(self):
  from plan_surface_references import native_matrix
  n=64;y,x=np.indices((n,n));v=np.zeros((n,n,8),'f4')
  v[...,0]=-(x-31.5)*1.2/63;v[...,2]=(y-31.5)*1.2/63;v[...,4]=1;v[...,6]=-1.45;v[...,7]=1
  c=camera(v,np.ones_like(x),'front')
  np.testing.assert_allclose(c['matrix'],native_matrix('front',n),atol=.00001)
  v[...,7]=0;c=camera(v,np.zeros_like(x),'front')
  self.assertFalse(c['inside'].any())
if __name__=='__main__':unittest.main()
