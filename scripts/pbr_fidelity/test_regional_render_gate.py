import unittest
from regional_render_gate import check
class Gate(unittest.TestCase):
 def setUp(self):
  self.v=['front','left'];self.r={k:{g:dict(muestras=4,mae_base=5.,mae_prueba=5.,repeticion_max=0) for g in ('entera','parche')} for k in self.v}
 def test_ties_not_success(self):self.assertFalse(check(self.r,self.v)['passes_photometric_gate'])
 def test_small_regression_not_bought_by_large_gain(self):
  self.r['left']['entera']['mae_prueba']=2.;self.r['front']['parche']['mae_prueba']+=.0001;d=check(self.r,self.v);self.assertFalse(d['passes_photometric_gate']);self.assertEqual(d['regressions'][0][0],'front/parche')
 def test_matching_control_and_genuine_gain(self):
  self.r['left']['parche']['mae_prueba']=4.9;self.assertTrue(check(self.r,self.v)['passes_photometric_gate'])
  self.r['front']['entera']['repeticion_max']=.001;self.assertFalse(check(self.r,self.v)['passes_photometric_gate'])
 def test_incomplete(self):
  del self.r['front']['parche']
  with self.assertRaises(ValueError):check(self.r,self.v)
