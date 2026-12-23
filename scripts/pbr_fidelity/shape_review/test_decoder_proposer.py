import json,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
from decoder_proposer import VIEWS,guides,bake,residual_atlas

class Proposer(unittest.TestCase):
 def test_authentic_guides(self):
  for extra in [(),('top',),('bottom',),('top','bottom')]:
   views=VIEWS[:4]+extra;refs=dict.fromkeys(views,'sha')
   self.assertEqual(guides(refs,refs,refs),list(views))
  with self.assertRaises(ValueError):guides({'front':'x'},{'front':'x'},{'front':'x'})
  with self.assertRaises(ValueError):guides(refs,refs,{**refs,'front':'changed'})
 def test_residual_bilinear_and_visibility(self):
  atlas=np.full((2,2,3),.25,'f4');ids=np.array([0,2,3],'i4')
  delta=np.broadcast_to(np.array([[0,.2],[.4,.6]],'f4')[:,:,None],(2,2,3))
  obs=np.array([[.5,.5,2],[1,1,1],[0,0,0]],'f4')
  result,n=residual_atlas(atlas,ids,[obs,obs],[delta,-delta/2])
  self.assertEqual(n,2);np.testing.assert_allclose(result.reshape(4,3)[:,0],[.325,.25,.4,.25])
  np.testing.assert_array_equal(atlas,np.full_like(atlas,.25))
 def test_export_codec_identity_and_no_approval(self):
  with tempfile.TemporaryDirectory() as tmp:
   run=Path(tmp);parent=run/'parent';out=run/'experiment';decoded=out/'decoder'
   parent.mkdir();decoded.mkdir(parents=True)
   base=np.arange(12,dtype='<f4').reshape(2,2,3)/12;base.tofile(parent/'albedo.f32')
   np.array([0,3],'<i4').tofile(run/'index.bin')
   doc=dict(size=2,seed='42',guideViews=list(VIEWS[:4]),parentSHA256={'test':'fixture'})
   names=[]
   for i,view in enumerate(VIEWS):
    np.array([[0,0,1],[100,99,0]],'<f4').tofile(run/f'obs{i}.bin')
    for kind in ['albedo','mr','vae-albedo','vae-mr']:
     key=f'{view}-{kind}.png';names.append(key)
     # deliberately unlike the parent: a codec round-trip is not a proposal
     Image.new('RGB',(512,512),(239,170,22)).save(decoded/key)
   (decoded/'proposal.json').write_text(json.dumps(dict(schema=1,seed='42',steps=[99],guideResolution=512,
    classifierFreeGuidance=3,views=list(VIEWS),guideViews=list(VIEWS[:4]),outputs=names)))
   path=bake(parent,out,doc,1)
   self.assertEqual(path.read_bytes(),(parent/'albedo.f32').read_bytes())
   self.assertFalse((run/'reviewed-albedo.f32').exists())
   self.assertEqual(json.loads((out/'proposal-atlas.json').read_text())['changed'],0)

if __name__=='__main__':unittest.main()
