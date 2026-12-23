import unittest,numpy as np
from .irregular_tracks import neighborhoods
class Irregular(unittest.TestCase):
 def test_disjoint_and_no_grazing_view(self):
  y,x=np.mgrid[:25,:25];a=np.stack((x,y),2).reshape(-1,2).astype(float);p=np.c_[a/420,np.zeros(len(a))];n=p*0+[0,0,1];b=a@np.array([[.9,.2],[-.1,1.]])
  ids,m=neighborhoods(p,n,np.stack([a,b],1),1);self.assertGreater(len(ids),2);self.assertEqual(len(np.unique(ids[m])),m.sum())
  b[:,1]=0;ids,_=neighborhoods(p,n,np.stack([a,b],1),1);self.assertEqual(len(ids),0)
