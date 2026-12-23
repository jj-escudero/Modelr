import unittest
from .render import validate_sampling

class SamplingProfile(unittest.TestCase):
 def test_valid_diagnostic_profiles(self):
  for n,s,a in ((1,0,False),(24,11,True),(96,73,False),(4096,2**31-1,True)):
   validate_sampling(dict(samples=n,seed=s,adaptive=a))
 def test_no_coercion_or_unknown_options(self):
  good=dict(samples=24,seed=11,adaptive=True)
  for patch in (dict(samples=True),dict(seed=False),dict(adaptive=1),dict(samples=0),dict(samples=4097),dict(seed=-1),dict(seed=2**31),dict(device='CPU'),dict(samples=24.0)):
   with self.subTest(patch=patch),self.assertRaises(ValueError):validate_sampling(good|patch)
  for bad in (None,[],{'samples':24,'seed':11}):
   with self.assertRaises(ValueError):validate_sampling(bad)
