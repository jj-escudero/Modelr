import json,tempfile,unittest
from pathlib import Path
import numpy as np
from physical_feedback import consensus,editable,active_tiles,receipt,VIEWS

class FeedbackTests(unittest.TestCase):
 def test_consensus_preclip_and_two_witnesses(self):
  v=np.ones((5,5),bool);z=np.ones((5,5,3))*20
  for masks,ds in [([v,~v],[z,z]),([v,v],[z,3*z])]:
   t,w,_=consensus(masks,ds);self.assertFalse(t.any() or w.any())
  t,w,n=consensus([v,v],[z,z+1]);np.testing.assert_allclose(t,12/255);self.assertTrue((n==2).all() and (w==1).all())
 def test_distributed_exact_anchors(self):
  e=editable((500,500));self.assertTrue((~e).any() and e.any());self.assertFalse(e[0,0]);self.assertTrue(e[0,96]);self.assertFalse(e[96,288])
 def test_mass_requirement_and_immutable_step_tile(self):
  w=np.zeros((512,512),'f4');z=np.zeros((*w.shape,3),'f4');w[20:24,20:24]=1
  self.assertEqual(active_tiles(w,z),[]);z[...,0]=1/255;self.assertEqual(active_tiles(w,z),[[0,0]])
  with tempfile.TemporaryDirectory() as td:
   p=Path(td);allowed={k:[] for k in VIEWS};allowed['back']=[[0,0],[0,8]]
   (p/'plan.json').write_text(json.dumps({'eligibleTiles':allowed}))
   def row(step):return dict(step=step,view=2,latentY=0,latentX=0,lossBefore=.5,lossReduction=.03,acceptedStep=.04)
   q=dict(steps=[199,99],physicalFeedback=[row(199),row(99)])
   self.assertTrue(receipt(q,p))
   q['physicalFeedback'][1]['latentX']=8
   with self.assertRaises(ValueError):receipt(q,p)
   q['physicalFeedback'].pop()
   with self.assertRaises(ValueError):receipt(q,p)
   q['steps']=[199];q['physicalFeedback'][0].update(acceptedStep=0,lossReduction=0)
   self.assertFalse(receipt(q,p))
   with self.assertRaises(ValueError):receipt(q,None)
 def test_no_evidence_abstains_before_allocating_decoder(self):
  import os
  from unittest.mock import patch
  import decoder_proposer as proposer
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);p=root/'parent';p.mkdir();exe=root/'decoder';exe.touch()
   with patch.dict(os.environ,{'REVIEW_DECODER':str(exe),'REGISTERED_CAMERAS':str(root/'reg'),'PBR_PHYSICAL_FEEDBACK':'1'},clear=True),patch.object(proposer,'prepare',return_value={}),patch.object(proposer,'route_options',return_value=([],'front',None)),patch('physical_feedback.feedback',return_value=None),patch.object(proposer,'decoder_slot',side_effect=AssertionError('unexpected model allocation')),patch.object(proposer.subprocess,'run',side_effect=AssertionError('unexpected child process')):
    proposer.callback(p,root/'out.f32')
   self.assertFalse((root/'out.f32').exists())
if __name__=='__main__':unittest.main()
