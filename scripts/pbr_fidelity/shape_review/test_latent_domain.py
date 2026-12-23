import unittest
import numpy as np
from latent_domain import latent_context

class PhysicalApertureTests(unittest.TestCase):
 def setUp(self):
  self.g=np.zeros((512,512,8),'f');self.g[...,5]=1;self.g[...,7]=1
  self.a=np.zeros((512,512),'f')
 def test_no_evidence(self):
  self.a[8,8]=.99
  self.assertFalse(latent_context(self.a,self.g).any())
 def test_context_is_one_ring_without_wrap(self):
  self.a[0,0]=1
  expected=np.zeros((64,64),'f');expected[0,0]=1;expected[1,0]=expected[0,1]=.5
  np.testing.assert_array_equal(latent_context(self.a,self.g),expected)
 def test_block_depth_normal_and_background(self):
  self.a[16,16]=1
  self.g[8:16,16:24,2]=.2
  self.g[24:32,16:24,5]=-1
  self.g[16:24,8:16,7]=0
  m=latent_context(self.a,self.g)
  self.assertEqual(m[2,2],1);self.assertEqual(m[2,3],.5);self.assertEqual(np.count_nonzero(m),2)
