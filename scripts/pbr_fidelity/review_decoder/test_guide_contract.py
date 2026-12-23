"""Cardinal guides are mandatory; six control/prior views are always mandatory."""
import json, math, os, subprocess, tempfile, unittest
from pathlib import Path
from PIL import Image
from paired_review import validate_inputs, digest
from verify_proposal import VIEWS

class GuideContract(unittest.TestCase):
 def test_registered_subsets(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp); cap=root/'capsule'; prior=root/'prior';cap.mkdir();prior.mkdir()
   mesh=root/'mesh';mesh.write_bytes(b'fixture')
   (prior/'fuentes.json').write_text(json.dumps(dict(sha256=digest(mesh),geometria=str(cap),impactos=dict.fromkeys(VIEWS,1))))
   png=root/'fixture.png';Image.new('RGB',(512,512)).save(png)
   raw=root/'fixture.f32'
   with raw.open('wb') as f:f.truncate(512*512*3*4)
   for view in VIEWS:
    for kind in ['n','p']:os.link(raw,cap/f'{view}-{kind}.f32')
    for kind in ['mr','albedo']:os.link(png,prior/f'{view}-{kind}.png')
   for view in VIEWS[:4]:os.link(png,cap/f'{view}.png')
   probe=os.environ.get('REVIEW_DECODER')
   def check(*flags):
    return subprocess.run([probe,cap,root/'no-weights',root/'new-output','23',prior,'--check-inputs',*flags],
                          text=True,capture_output=True)
   for optional in [(),('top',),('bottom',),('top','bottom')]:
    with self.subTest(optional=optional):
     for view in VIEWS[4:]:
      path=cap/f'{view}.png';path.unlink(missing_ok=True)
      if view in optional:os.link(png,path)
     guides=list(VIEWS[:4]+optional)
     receipt=validate_inputs(mesh,cap,prior,prior)
     self.assertEqual(receipt['guideViews'],guides)
     self.assertEqual([v for v in VIEWS if f'capsule/{v}.png' in receipt['inputs']],guides)
     if probe:
      result=check();self.assertEqual(result.returncode,0,result.stderr)
      self.assertEqual(result.stdout.splitlines()[0],'guides='+','.join(guides)+' outputs='+','.join(VIEWS))
      for key in VIEWS:
       result=check('--appearance-anchor',key)
       if key in guides:
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('conditioningOrder='+','.join([key]+[v for v in guides if v!=key]),result.stdout)
       else:self.assertNotEqual(result.returncode,0)
   if probe:
    last=0
    for n in range(1,11):
     result=check('--review-steps',str(n)); self.assertEqual(result.returncode,0,result.stderr)
     if n==1:self.assertEqual(result.stdout,check().stdout)
     fields=dict(pair.split('=') for pair in result.stdout.splitlines()[1].split())
     self.assertEqual(list(map(int,fields['steps'].split(','))),list(range(999,0,-100))[-n:])
     sigma=float(fields['sigma']);alpha=float(fields['alpha'])
     self.assertGreater(sigma,last);self.assertAlmostEqual(alpha,1/math.hypot(1,sigma),places=6);last=sigma
    for bad in ['0','11','abc']:self.assertNotEqual(check('--review-steps',bad).returncode,0)
   (cap/'left.png').unlink()
   with self.assertRaises(FileNotFoundError):validate_inputs(mesh,cap,prior,prior)
   if probe:self.assertNotEqual(check().returncode,0)
   os.link(png,cap/'left.png');(cap/'bottom.png').unlink();(prior/'bottom-mr.png').unlink()
   with self.assertRaises(FileNotFoundError):validate_inputs(mesh,cap,prior,prior)
   if probe:self.assertNotEqual(check().returncode,0)
   self.assertFalse((root/'new-output').exists())

if __name__=='__main__':unittest.main()
