"""Negative controls for a rejected experimental contrast model, not an acceptance test."""
import unittest
import numpy as np
from shading_residual import proposal
class Contrast(unittest.TestCase):
 def setUp(self):
  self.m=np.ones((72,72),bool);self.m[:10]=self.m[-10:]=False;self.m[:,:10]=self.m[:,-10:]=False
  self.z=np.ones((72,72),'f')
 def test_uniform_material_should_not_brighten(self):
  a=np.zeros((72,72,3),'f')+[60,78,67];b=a*1.35
  self.assertFalse(proposal(a,b,self.z,self.m).any())
 def test_already_supported_soft_shadow(self):
  x=np.arange(72)[None,:];r=np.repeat((.7+.3*np.sin(x/12)),72,axis=0)[...,None]*[100,130,110]
  self.assertFalse(proposal(r,r,self.z,self.m).any())
 def test_unsupported_areas(self):
  r=np.full((72,72,3),130,'f');o=r.copy();o[:,21:29]=50
  self.assertFalse(proposal(o,r,self.z,np.zeros_like(self.m)).any())
if __name__=='__main__':unittest.main()
