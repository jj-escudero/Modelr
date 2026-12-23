"""Small controlled negatives for the experimental detectors, independent of character shape."""
import unittest
import numpy as np
from guide_lines import detect
from unsupported_marks import find_marks
class Detectors(unittest.TestCase):
 def setUp(self):
  self.base=np.full((100,100,3),160,'f');self.valid=np.ones((100,100),bool);self.valid[:8]=self.valid[-8:]=False;self.valid[:,:8]=self.valid[:,-8:]=False
  self.z=np.full((100,100),-1.3,'f')
 def test_line_and_legitimate_break(self):
  ref=self.base.copy();ref[45:48,20:43]=[64,81,143];ref[45:48,58:80]=[64,81,143]
  score,_=detect(ref,self.base,self.valid,self.z,True)
  self.assertGreater(score[46,31],.5);self.assertGreater(score[46,67],.5)
  self.assertFalse(score[:,47:54].any())
  self.assertFalse(detect(ref,ref,self.valid,self.z,True)[0].any())
 def test_neutral_shading_edge(self):
  ref=self.base.copy();ref[45:48,15:85]=80
  self.assertFalse(detect(ref,self.base,self.valid,self.z,True)[0].any())
 def test_absent_mark_but_not_valid_decoration(self):
  old=self.base.copy();old[48:53,48:53]=248
  new,score,*_=find_marks(old,self.base,self.z,self.valid,True,True)
  self.assertEqual(score[50,50],1);np.testing.assert_equal(new[50,50],self.base[50,50])
  self.assertFalse(find_marks(old,old,self.z,self.valid,True,True)[1].any())
 def test_displaced_true_mark_and_long_light(self):
  old=self.base.copy();old[48:54,48:54]=254
  self.assertFalse(find_marks(old,np.roll(old,3,axis=1),self.z,self.valid,True,True)[1].any())
  old=self.base.copy();old[49:52,30:70]=250
  self.assertFalse(find_marks(old,self.base,self.z,self.valid,True,True)[1].any())
 def test_finish_requires_independent_enclosed_witness(self):
  from finish_witness import proposal
  col=np.full((100,100,3),145,'f');mark=np.zeros(self.z.shape,bool);mark[45:55,45:55]=True
  self.assertFalse(proposal(col,mark,self.z,self.valid)[1].any())
  col[47:53,47:53,1]=20;col[49:51,20:80,2]=30
  new,confidence=proposal(col,mark,self.z,self.valid)
  self.assertEqual(new[50,50,1],145);self.assertEqual(confidence[50,50,1],1)
  np.testing.assert_equal(new[:,:,2],col[:,:,2]);np.testing.assert_equal(new[:,:,0],col[:,:,0])
if __name__=='__main__':unittest.main()
