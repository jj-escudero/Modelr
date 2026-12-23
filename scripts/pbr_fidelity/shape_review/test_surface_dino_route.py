import json,tempfile,unittest
from pathlib import Path
import numpy as np
from surface_dino_route import donors
from decoder_proposer import route_options
class Donors(unittest.TestCase):
 def test_geometry_not_view_label(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);order=['front','left','back','right'];(p/'plan.json').write_text(json.dumps({'conditioningOrder':order}))
   for g in (32,64):
    s=g*g;w=np.zeros((6,s,4),'f');ix=np.zeros_like(w,dtype='i4');c=np.ones((6,s),'f')
    w[...,0]=1;ix[0,:,0]=s+s//4 # back even for a generated control named front
    ix[1,:,0]=s if g==32 else s+s//4 # disagreement
    ix[2,:s//2,0]=s # equal front and left
    ix[3,:,0]=s;c[3]=0 # no support
    for name,x in [('indices.i32',ix),('confidence.f32',c),('weights.f32',w)]:x.tofile(p/f'{g}-{name}')
   self.assertEqual(donors(p),['back','front','front','front','front','front'])
 def test_needs_plan(self):
  with self.assertRaises(ValueError):route_options(None,None,None,{'guideViews':['front']},{'PBR_SURFACE_DINO':'1'})
