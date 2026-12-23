from pathlib import Path
import tempfile,unittest
import numpy as np
from perfil_silueta import chords,limit_step
class ProfileTests(unittest.TestCase):
 def setUp(self):
  self.y,self.x=np.indices((80,80));x=self.x;y=self.y
  self.m=(x>=12)&(x<66)&(y>=8)&(y<72)
  self.u=np.zeros((80,80,4),'f');self.u[...,3]=self.m
  self.img=lambda val:np.repeat(np.where(self.m,val,0)[...,None],3,axis=2).astype('f')
  self.field=np.clip((x-16)/40.,0,1)*32
  self.base=self.img(92+2*self.field);self.parent=self.img(92+1.55*self.field)
 def calc(self,g,m=None):
  return chords(self.base,self.parent,g,self.u,self.m if m is None else m)
 def test_positive_without_pasting_absolute_guide(self):
  a=self.calc(self.img(65+.48*self.field));b=self.calc(self.img(85+.48*self.field))
  self.assertLess(float(a[20:60,45:56].mean()),-6)
  np.testing.assert_allclose(a,b,atol=.01)
  self.assertFalse(a[~self.m].any())
 def test_already_supported_contrast_is_not_compressed(self):
  self.assertFalse(self.calc(self.img(62+1.55*self.field)).any())
 def test_foreign_silhouette_is_rejected(self):
  self.assertFalse(self.calc(self.img(60+.48*self.field),np.zeros_like(self.m)).any())
 def test_intervening_depth_break(self):
  self.u[...,2]=(self.x>=31)*.4
  self.assertFalse(self.calc(self.img(60+.48*self.field)).any())
 def test_noop_does_not_require_camera_buffers(self):
  with tempfile.TemporaryDirectory() as d:
   j=Path(d);np.arange(12,dtype='i4').tofile(j/'index.bin');a=np.full((3,4,3),95,'B')
   self.assertTrue(np.array_equal(a,limit_step(j,a,a)))
 def test_veto_rejects_coloured_update(self):
  with tempfile.TemporaryDirectory() as d:
   j=Path(d);np.arange(12,dtype='i4').tofile(j/'index.bin');a=np.full((3,4,3),95,'B');b=a.copy();b[...,1]-=8
   with self.assertRaises(ValueError):limit_step(j,a,b)
 def test_registered_refinement_executes_real_inputs_and_abstains_on_uniform_surface(self):
  from PIL import Image
  from perfil_silueta import refine
  with tempfile.TemporaryDirectory() as d:
   j=Path(d);idx=np.arange(64,dtype='i4');idx.tofile(j/'index.bin')
   u=np.zeros((512,512,4),'f');u[64:448,64:448,3]=1;u.tofile(j/'front.f32')
   Image.fromarray((u[...,3]*255).astype('B')).save(j/'front-mask.png')
   Image.new('RGB',(512,512),(90,90,90)).save(j/'front-ref.png')
   np.tile([152.,152.,1.],(len(idx),1)).astype('f').tofile(j/'obs0.bin')
   base=np.full((8,8,3),110,'B');parent=base-8
   result,report=refine(j,j,base,parent)
   np.testing.assert_array_equal(result,parent)
   self.assertEqual(report['front']['texels'],0)
