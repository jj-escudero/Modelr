import json,tempfile,unittest
from pathlib import Path
from decoder_proposer import route_options,check_route
class Routing(unittest.TestCase):
 def test_default_and_invalid(self):
  d={'guideViews':['front','left','back','right']};self.assertEqual(route_options(None,None,None,d,{}),([], 'front',None))
  with self.assertRaises(ValueError):route_options(None,None,None,d,{'PBR_APPEARANCE_ANCHOR':'bottom'})
  with self.assertRaises(ValueError):route_options(None,None,None,d,{'PBR_REGISTERED_ATTENTION':'yes'})
 def test_receipt_must_match(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);f=p/'proposal.json';order=['left','front','back','right'];d={'guideViews':['front','left','back','right']};r={**d,'appearanceAnchor':'left','conditioningOrder':order}
   (p/'plan.json').write_text(json.dumps({'conditioningOrder':order,'grids':[8],'stats':{'8':{'active':11}}}))
   f.write_text(json.dumps(r))
   with self.assertRaises(ValueError):check_route(f,d,'left',p)
   r['surfaceReferenceActiveRows']={'384':11};f.write_text(json.dumps(r));check_route(f,d,'left',p)
   with self.assertRaises(ValueError):check_route(f,d,'left',None)
   with self.assertRaises(ValueError):check_route(f,d,'front',p)
if __name__=='__main__':unittest.main()
