import os,sys,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from physical_gate import disjoint as d
V=d.NAMES[:4]
def report(gains=1):
 return {lab:{k:dict(gana=int(k=='left')*gains,pierde=0,color_peor3=0,detalle_peor3=0) for k in V} for lab in ('nativa','intermedia','alterna')}
class DisjointTests(unittest.TestCase):
 def test_batches_do_not_overlap_even_if_only_last_guide_conflicts(self):
  ids={1:1,2:2,3:3};b={k:{i:([i*30,0],[i*30+10,10]) for i in ids} for k in d.NAMES}
  b['bottom'][3]=b['bottom'][1]
  batches=d.groups(ids,b)
  self.assertEqual(sorted(sum(batches,[])),[1,2,3]);self.assertFalse(any(1 in g and 3 in g for g in batches))
 def test_doses_preserve_anchors_unowned_and_unchosen(self):
  a=np.zeros((1,5,3),'B');b=np.full_like(a,100);b[0,2]=0
  z=d.compose(a,b,np.array([[1,2,1,-1,3]]),{1:.25,2:.5})
  self.assertEqual(z[0,:,0].tolist(),[25,50,0,0,0])
 def test_observe_spill_and_alternate_veto(self):
  r=d.Regions({'left':{1:([0,0],[1,1])}},[1]);shape=(512,512);e={k:np.zeros(shape,bool) for k in d.METRICS};e['gana'][0,0]=True;e['pierde'][4,4]=True
  r.observe('nativa','left',e,e['pierde']);self.assertTrue(r.spill);self.assertEqual(r.results[1]['nativa']['left']['pierde'],0)
  r.results={1:report(),2:report()};r.results[1]['alterna']['front']['color_peor3']=1
  best={};r.options(V,.25,best);self.assertEqual(set(best),{2})
 def test_reserve_must_have_every_guide_and_no_damage_at_all_sizes(self):
  row=dict(visible=100,gains=1,losses=0,worse_color_over3=0,worse_detail_over3=0)
  q={'all_scales_supported':True,'scales':{str(n):{k:row.copy() for k in V} for n in (1024,1280,1536)}}
  self.assertTrue(d.supported(q,V));q['scales']['1024']['right']['worse_color_over3']=1;self.assertFalse(d.supported(q,V))
  q['scales']['1024'].pop('right');self.assertFalse(d.supported(q,V))
 def test_reserve_rejection_has_no_second_search(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);p=root/'parent';p.mkdir();glb=root/'union.glb'
   for f in (glb,glb.with_suffix('.png'),p/'checkpoint.glb',root/'luces.json'):f.write_bytes(b'test')
   def reject(parent,glb,png,light,out):out.mkdir();(out/'audit.json').write_text('{}')
   with patch.object(d,'search',return_value=(None,glb,{})) as search,patch('physical_gate.audit_scales.run',side_effect=reject) as qa:
    self.assertIsNone(d.audited(p,root,lambda n:root/'cams',V,None,None,None,None,None));search.assert_called_once();qa.assert_called_once()
 def test_frozen_candidate_accepted_only_if_unchanged(self):
  from physical_gate.gate import sha
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);p=root/'parent';p.mkdir();glb=root/'union.glb'
   for f in (glb,glb.with_suffix('.png'),p/'checkpoint.glb',root/'luces.json'):f.write_bytes(b'original')
   row=dict(visible=100,gains=1,losses=0,worse_color_over3=0,worse_detail_over3=0)
   q=dict(candidate=sha(glb),parent=sha(p/'checkpoint.glb'),lights=sha(root/'luces.json'),all_scales_supported=True,
      scales={str(n):{k:row for k in V} for n in (1024,1280,1536)})
   def check(alter):
    def audit(parent,cand,png,light,out):
     if alter:png.write_bytes(b'swapped')
     out.mkdir(exist_ok=True);(out/'audit.json').write_text(json.dumps(q))
    result=(None,glb,{})
    with patch.object(d,'search',return_value=result),patch('physical_gate.audit_scales.run',side_effect=audit):
     return d.audited(p,root,lambda n:root/'cams',V,None,None,None,None,None)
   self.assertIsNotNone(check(False));self.assertIsNone(check(True))
 def test_search_rerenders_heterogeneous_union_and_obeys_full_frame_veto(self):
  a=np.zeros((1,2,3),'B');b=np.full_like(a,100);f=np.array([[1,2]]);calls=[]
  boxes={k:{1:([0,0],[1,1]),2:([511,511],[511,511])} for k in V}
  def physical(tag,image,observe):
   calls.append((tag,image[0,:,0].tolist()))
   for lab in ('nativa','intermedia','alterna'):
    for k in V:
     event={n:np.zeros((2,2),bool) for n in d.METRICS}
     event['gana'][0,0]=image[0,0,0]==25;event['gana'][1,1]=image[0,1,0]==50
     observe(lab,k,event,np.zeros((2,2),bool))
   return False,None,{},set()  # actual full union fails; local successes cannot publish
  with patch.object(d,'nominations',return_value={1:1,2:2}),patch.object(d,'boxes',return_value=boxes):
   v=d.search(Path('/tmp/x'),None,None,V,f,a,b,physical,lambda *a:None)
  self.assertIsNone(v);self.assertEqual([x[1] for x in calls],[[25,25],[50,50],[25,50]])
if __name__=='__main__':unittest.main()
