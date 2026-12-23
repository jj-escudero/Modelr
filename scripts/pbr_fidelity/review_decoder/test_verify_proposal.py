import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from verify_proposal import VIEWS,KINDS,verify


class DecoderOutput(unittest.TestCase):
    def test_require_complete_run_and_all_images(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);names=[f"{v}-{k}.png" for v in VIEWS for k in KINDS]
            img=Image.new("RGB",(512,512))
            for n in names: img.save(root/n)
            with self.assertRaises(FileNotFoundError):verify(root,123)
            manifest=dict(schema=1,seed="123",steps=[99],guideResolution=512,
                          classifierFreeGuidance=3,views=list(VIEWS),outputs=names)
            (root/"proposal.json").write_text(json.dumps(manifest))
            self.assertEqual(len(verify(root,123)),24)
            with self.assertRaises(ValueError):verify(root,456)
            deeper=dict(manifest,steps=[299,199,99],reviewSteps=3,initialSigma=1.,initialAlpha=2**-.5)
            (root/"proposal.json").write_text(json.dumps(deeper))
            self.assertEqual(len(verify(root,123,3)),24)
            with self.assertRaises(ValueError):verify(root,123)
            one=dict(deeper,canonicalFrameSHA256='a'*64,noiseSHA256='b'*64,canonicalRole='canonical',guideViews=['back'],conditioningOrder=['back'],appearanceAnchor='back')
            (root/'proposal.json').write_text(json.dumps(one))
            self.assertEqual(len(verify(root,123,3,canonical_donor='back')),24)
            with self.assertRaises(ValueError):verify(root,123,3)
            with self.assertRaises(ValueError):verify(root,123,3,canonical_donor='front')
            (root/'proposal.json').write_text(json.dumps(dict(one,canonicalFrameSHA256='!'*64)))
            with self.assertRaises(ValueError):verify(root,123,3,canonical_donor='back')
            deeper["steps"]=[999,499,99]
            (root/"proposal.json").write_text(json.dumps(deeper))
            with self.assertRaises(ValueError):verify(root,123,3)
            (root/"proposal.json").write_text(json.dumps(manifest))
            Image.new("RGB",(256,512)).save(root/names[-1])
            with self.assertRaises(ValueError):verify(root,123)

    def test_layout_diagnostics_cannot_be_ordinary_proposals(self):
        import math
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);names=[f"{v}-{k}.png" for v in VIEWS for k in KINDS]
            img=Image.new("RGB",(512,512))
            for n in names:img.save(root/n)
            r=dict(step=699,state='1'*64,baseVelocity='2'*64,role='registered')
            m=dict(schema=1,seed='123',steps=list(range(699,0,-100)),reviewSteps=7,
                   guideResolution=512,classifierFreeGuidance=3,views=list(VIEWS),outputs=names,
                   initialSigma=4.,initialAlpha=1/math.sqrt(17),
                   layoutImpulse=r,expertTrace=[dict(r)])
            def save():(root/'proposal.json').write_text(json.dumps(m))
            save()
            with self.assertRaises(ValueError):verify(root,123,7)
            self.assertEqual(len(verify(root,123,7,impulse_role='registered')),24)
            m['expertTrace'][0]['state']='3'*64;save()
            with self.assertRaises(ValueError):verify(root,123,7,impulse_role='registered')
            m['expertTrace']=[dict(r),dict(r,step=599)];save()
            with self.assertRaises(ValueError):verify(root,123,7,impulse_role='registered')
