import numpy as np,unittest
from .spectral_step import RECIPES,nominate
class SpectralSteps(unittest.TestCase):
 def test_do_not_synthesize_recipe_from_separate_votes(self):
  a=np.zeros((7,4),bool);a[RECIPES.index(3),:2]=True;a[RECIPES.index(6),0]=True;a[RECIPES.index(1),2]=True
  r=nominate(a,np.array([[10,7,1],[9,9,1],[0,20,7],[1,1,1]],dtype='i2'))
  np.testing.assert_equal(r,[6,3,0,0])
 def test_byte_subtraction_not_allowed_to_wrap(self):
  a=np.ones((7,1),bool);np.testing.assert_equal(nominate(a,np.array([[-128,5,-12]],'i2')),[2])
