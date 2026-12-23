import unittest
import numpy as np
from .measure import linear
from .normal_envelope import evidence
class NormalEnvelopeTests(unittest.TestCase):
    def test_exact_pigment_and_irrelevant_shading(self):
        photo=np.full((2,2,3),140.);p=np.full((2,2,2,3),linear(90.));q=p.copy();q[0]=linear(135.)
        r=evidence(p,q,photo);self.assertEqual(r['robust'].tolist(),[True,False])
        self.assertTrue((r['robust']<=r['nominal']).all())
    def test_changing_normals_can_reverse_apparent_gain(self):
        g=np.full((1,2,3),128.);p=np.full((1,2,2,3),linear(80.));q=p.copy()
        q[:,:,0]=linear(125.);p[:,:,1]=linear(128.);q[:,:,1]=linear(165.)
        r=evidence(p,q,g);self.assertTrue(r['nominal'][0]);self.assertFalse(r['robust'][0])
    def test_opposite_endpoint_errors_cancel_in_the_middle(self):
        g=np.full((1,2,3),160.);center=linear(g)[:,:,None,:]
        p=center+np.array([-.10,.1])[None,None,:,None];q=np.repeat(center+.01,2,axis=2)
        r=evidence(p,q,g);self.assertTrue(r['nominal'][0]);self.assertFalse(r['robust'][0]);self.assertTrue((r['lowerBound']<0).all())
    def test_one_camera_is_not_corroboration(self):
        g=np.full((1,2,3),128.);p=np.full((1,2,2,3),linear(70.));q=p.copy();q[:,0]=linear(128.)
        self.assertFalse(evidence(p,q,g)['robust'][0])
