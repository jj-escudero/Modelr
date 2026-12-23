"""Small input/guard tests, no laboratory archive required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
import bridge_fusion as b

class GuardTests(unittest.TestCase):
    def test_rejects_unestablished_bridge_before_search(self):
        image=np.zeros((90,90,3),'f')+105
        mask=np.zeros(image.shape[:2],bool);mask[20:40,40:44]=True
        proposal=image.copy();proposal[mask]=20
        valid=np.ones(mask.shape,bool)
        alpha,regions=b.analyze(image.copy(),proposal,image,proposal,mask,image,np.zeros(mask.shape),valid)
        self.assertEqual(regions[0]['status'],'bridge not established in base')
        self.assertEqual(alpha.max(),0)
        self.assertEqual(regions[0]['existingBridgeSupport'],0)
    def test_incomplete_endpoint_still_vetoed_on_established_base(self):
        image=np.zeros((90,90,3),'f')+105
        mask=np.zeros(image.shape[:2],bool);mask[20:40,40:44]=True
        proposal=image.copy();proposal[mask]=20
        alpha,regions=b.analyze(proposal.copy(),proposal,image,proposal,mask,image,np.zeros(mask.shape),np.ones(mask.shape,bool))
        self.assertEqual(regions[0]['status'],'two ends not confirmed')
        self.assertEqual(regions[0]['existingBridgeSupport'],1)
        self.assertEqual(alpha.max(),0)
    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'before.png';f.write_bytes(b'original')
            with self.assertRaises(ValueError):b.run(Path(d),Path(d),Path(d),f,f,f)
            self.assertEqual(f.read_bytes(),b'original')
if __name__=='__main__':unittest.main()
