import unittest
import numpy as np
from trace_profile import tracks,paired
class TestProfile(unittest.TestCase):
 def scene(self,vertical=False,grey=False):
  y,x=np.indices((120,150));u,v=(y,x) if vertical else (x,y);mid=60+.002*(u-60)**2
  host=np.array([184,173,165]);pig=np.array([33,-57,16]) if not grey else np.array([-48,-48,-48]);im=host+np.exp(-.5*((v-mid)/2)**2)[...,None]*pig
  return im.astype('f'),(abs(v-mid)<1.5)&(u>50)&(u<72),np.ones(x.shape,bool)
 def test_tracks_horizontal_vertical(self):
  for vert in (False,True):
   im,s,m=self.scene(vert);p=tracks(im,s,m);self.assertEqual(len(p),1)
   t=p[0]['path'];u,v=(t[:,0],t[:,1]) if vert else (t[:,1],t[:,0]);self.assertGreater(np.ptp(u),75);self.assertLess(np.median(abs(v-60-.002*(u-60)**2)),1)
 def test_neutral_or_unwitnessed(self):
  im,s,m=self.scene(grey=True);self.assertEqual(tracks(im,s,m),[])
  im,s,m=self.scene();a=tracks(im,s,m);self.assertTrue(a);self.assertEqual(paired(a,[],150),[])
 def test_stops_at_invalid_surface_and_matches_only_counterpart(self):
  im,s,m=self.scene();m[:,85:88]=False;t=tracks(im,s,m);self.assertLess(t[0]['path'][:,1].max(),85)
  match=tracks(im[:,::-1],s[:,::-1],m[:,::-1]);self.assertEqual(paired(t,match,150),[(0,0)])
  for u in match:u['path'][:,0]+=15
  self.assertEqual(paired(t,match,150),[])
