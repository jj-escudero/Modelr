import unittest,tempfile
from pathlib import Path
from PIL import Image
import numpy as np
from single_photo_experts import joint,weights,compatible,require_distinct_photos
class SinglePhotoExpertTests(unittest.TestCase):
 def test_file_encoding_or_invisible_rgb_is_not_another_camera(self):
  with tempfile.TemporaryDirectory() as d:
   a,b=Path(d)/'a.png',Path(d)/'b.png';pixels=np.full((7,13,4),180,'B');pixels[...,3]=255;pixels[0,0,3]=0
   Image.fromarray(pixels).save(a,compress_level=0);pixels[0,0,:3]=42;Image.fromarray(pixels).save(b,compress_level=9)
   self.assertNotEqual(a.read_bytes(),b.read_bytes())
   with self.assertRaisesRegex(ValueError,'duplicate visible photo'):require_distinct_photos([a,b])
   pixels[2,2,:3]=52;Image.fromarray(pixels).save(b);require_distinct_photos([a,b])
 def test_same_samples_must_correspond_and_order_is_preserved(self):
  v=np.zeros((4,16,4),bool);q=np.broadcast_to(np.array([1.,2.,3.,5.]),v.shape)
  v[0,:,0]=True;v[1,:8,0]=True;v[1,8:,1]=True
  v[2,:10,1:3]=True;v[3,:9,1:3]=True
  w=joint(v,q);np.testing.assert_equal(w[[0,1,3]],0)
  np.testing.assert_allclose(w[2],[0,.4,.6,0])
  np.testing.assert_array_equal(joint(v[...,::-1],q[...,::-1]),w[...,::-1])
 def test_occluded_or_masked_partner_does_not_authorize_self(self):
  y,x=np.indices((512,512));p=np.stack((y/512.,x/512.,0*x),-1);n=np.zeros_like(p);n[...,2]=1
  mat=np.diag([512,512,1]);mat=np.vstack((mat,[0,0,0]));ok=np.ones(y.shape,bool)
  g=dict(position=p,normal=n,eye=np.array([0,0,1]),hit=ok,inside=ok,matrix=mat)
  w=weights(g,[g,g]);np.testing.assert_allclose(w,.5)
  for other in [dict(g,position=p+[0,0,.03]),dict(g,inside=~ok),dict(g,normal=-n)]:
   np.testing.assert_equal(weights(g,[g,other]),0)
 def test_atlas_observations_must_agree_in_space_and_normal(self):
  p=np.zeros((4,3));n=p.copy();n[:,2]=1;q=p.copy();q[1,0]=.007;m=n.copy();m[2]*=-1
  v=[(np.ones(4,bool),p,n),(np.array([1,1,1,0],bool),q,m)]
  np.testing.assert_equal(compatible(v,0,1),[1,0,0,0])
if __name__=='__main__':unittest.main()
