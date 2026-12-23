import copy, unittest
from composite_transition_guard import missing_evidence, CARDINAL
class CompositeGuardTests(unittest.TestCase):
    def setUp(self):
        self.rows={v:{s:{'ajuste':dict(n=100,gana=0,pierde=0),'fuera':dict(n=100,gana=90,pierde=0)} for s in ('entera','parche')} for v in CARDINAL}
    def test_holdout_wins_do_not_replace_missing_material_evidence(self):
        self.assertEqual(len(missing_evidence(self.rows,CARDINAL)),2)
    def test_independent_scales_and_no_compensation(self):
        self.rows['left']['entera']['ajuste']['gana']=5
        self.assertEqual(missing_evidence(self.rows,CARDINAL),['no_confirmed_gain:parche'])
        self.rows['left']['parche']['ajuste']['gana']=5
        self.assertEqual(missing_evidence(self.rows,CARDINAL),[])
        self.rows['back']['entera']['ajuste']['pierde']=1
        self.assertEqual(missing_evidence(self.rows,CARDINAL),['fit_regression:back/entera'])
    def test_real_cameras_only(self):
        with self.assertRaises(ValueError):missing_evidence(self.rows,tuple(CARDINAL)+('top',))
        rows=copy.deepcopy(self.rows);rows['bottom']=rows['back']
        self.assertEqual(len(missing_evidence(rows,tuple(CARDINAL)+('bottom',))),2)
    def test_impossible_counts(self):
        self.rows['left']['parche']['ajuste'].update(n=2,gana=2,pierde=1)
        with self.assertRaises(ValueError):missing_evidence(self.rows,CARDINAL)
    def test_exact_parent_on_abstention_and_stale_candidate_fails(self):
        from composite_transition_guard import review
        from hashlib import sha256
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            p,c=Path(d)/'parent',Path(d)/'candidate';p.write_bytes(b'parent');c.write_bytes(b'trial')
            args=dict(parent=p,expected_parent_sha256=sha256(p.read_bytes()).hexdigest(),
                      candidate=c,rendered_candidate_sha256=sha256(c.read_bytes()).hexdigest())
            self.assertEqual(review(self.rows,CARDINAL,**args)['retained_parent'],str(p))
            c.write_bytes(b'new trial')
            with self.assertRaises(ValueError):review(self.rows,CARDINAL,**args)
