from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pbr_occlusion_trial/experiments/edge_witness'))
from evidence_geo import compatible_edits

class CorrectionEvidence(unittest.TestCase):
 def test_equal_output_is_not_equal_correction(self):
  target=np.array([[90.,90.,90.]])
  aligned=target-np.array([[40.,40.,40.]])
  opposite=target-np.array([[190.,190.,190.]])
  self.assertFalse(compatible_edits(aligned,opposite).item())
  self.assertTrue(compatible_edits(aligned,aligned*.12).item())
 def test_chroma_roughness_and_absent_witness(self):
  np.testing.assert_array_equal(compatible_edits(np.array([[0,1.],[1,0],[0,0]]),np.array([[1,0.],[8,.3],[0,0]])),[False,True,False])
 def test_check_origin_as_well_as_each_step(self):
  u=np.array([[1.,0.],[.71,.71],[0.,1.]])
  self.assertTrue(compatible_edits(u[:-1],u[1:]).all());self.assertFalse(compatible_edits(u[0],u[-1]))
