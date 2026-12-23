import unittest
from nonworsening_patch_evidence import score
class Patch(unittest.TestCase):
 def test_neutral_chromatic_veto(self):
  self.assertEqual(score([8,0],[4,0]),4);self.assertEqual(score([8,0],[4,-3]),-3)
 def test_different_criteria(self):
  self.assertEqual(score([8,0],[0,9]),0);self.assertEqual(score([0,5],[0,3]),3)
