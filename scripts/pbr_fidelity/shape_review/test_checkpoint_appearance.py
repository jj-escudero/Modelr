import unittest
from checkpoint_appearance import options,verify_mode
class TestProfile(unittest.TestCase):
 def test_legacy_and_enabled_are_disjoint(self):
  enabled={'projectedNullDino':True,'dinoInputPixels':224,'dinoTokenCount':257,'nullDinoRMS':.53}
  self.assertEqual(options('0',None,None,None),[]);verify_mode('0',{});verify_mode('1',enabled)
  for mode,d in [('1',{}),('0',enabled),('1',{**enabled,'nullDinoRMS':float('nan')}),('1',{**enabled,'nullDinoRMS':0}),('1',{**enabled,'dinoTokenCount':1370})]:
   with self.assertRaises(ValueError):verify_mode(mode,d)
