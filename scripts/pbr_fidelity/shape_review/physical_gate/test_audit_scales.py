import unittest,tempfile
from pathlib import Path
import numpy as np
from .audit_scales import measure,same_surface
class Audit(unittest.TestCase):
 def test_differing_normal_cache_only(self):
  with tempfile.TemporaryDirectory() as t:
   a,b=[Path(t)/k for k in ('a','b')];x=np.r_[np.array([3,1]),np.arange(27)].astype('<u4');x.tofile(a)
   y=x.copy();y[12]+=1;y.tofile(b);self.assertTrue(same_surface(a,b))
   for i in [0,2,20,28]:
    y=x.copy();y[i]+=1;y.tofile(b);self.assertFalse(same_surface(a,b))
 def test_visibility_ambiguity_and_silhouette_are_not_wins(self):
  n=48;alpha=np.ones((n,n,1),'f');ref=np.zeros((n,n,3),'f');v=np.zeros((n,n),bool);v[5:40,5:40]=True
  p=np.concatenate([np.full_like(ref,.02),alpha],2);q=p.copy();q[12:22,12:22,:3]=0
  r=measure(p,q,ref,v,512);self.assertEqual(r['gains'],100);self.assertEqual(r['losses'],0)
  q[12,12,3]=0
  with self.assertRaises(ValueError):measure(p,q,ref,v,512)

 def test_nonfinite_cannot_clip_to_a_valid_color_or_poison_nearby_detail(self):
  p=np.zeros((32,32,4),'f');p[...,3]=1;ref=p[...,:3].copy();mask=np.ones((32,32),bool);mask[0,0]=False
  for x in (np.nan,np.inf,-np.inf):
   for xy in ((12,12),(0,0)):
    q=p.copy();q[xy][1]=x
    with self.assertRaises(ValueError):measure(p,q,ref,mask,512)
  q=p.copy();q[12,12,1]=3 # legitimate above-display-white radiance
  self.assertGreater(measure(p,q,ref,mask,512)['visible'],0)
