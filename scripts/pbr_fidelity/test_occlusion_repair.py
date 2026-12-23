"""Small format/abstention/output guards, independent of production archives."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import numpy as np
import occlusion_repair as app

class GuardTests(unittest.TestCase):
    def test_format_rejects_dimensions_and_transparency(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'texture.png'
            Image.new('RGBA',(8,8),(2,3,4,0)).save(p)
            with self.assertRaises(ValueError):app.image_format(p,(8,8))
            Image.new('RGBA',(8,8),(2,3,4,255)).save(p)
            app.image_format(p,(8,8))
            with self.assertRaises(ValueError):app.image_format(p,(16,16))

    def test_existing_out_preserved_before_reading_job(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'input.png';p.write_bytes(b'original')
            with patch('sys.argv',['run',d,d,str(p),'--out',str(p)]):
                with self.assertRaises(ValueError):app.main()
            self.assertEqual(p.read_bytes(),b'original')

    def test_duplicate_sparse_ids_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);png=path/'test.png';Image.new('RGB',(2048,2048)).save(png)
            np.array([3,3],dtype='<i4').tofile(path/'index.bin')
            with self.assertRaisesRegex(ValueError,'sparse texel'):app.validate(path,path,png)

if __name__=='__main__':unittest.main()
