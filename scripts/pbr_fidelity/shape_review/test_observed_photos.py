import tempfile,unittest
from pathlib import Path
from PIL import Image
from observed_photos import unique_sources,require_distinct_photos,visible_id

class VisiblePhotos(unittest.TestCase):
 def test_drop_both_hidden_rgb_twins_not_unrelated_camera(self):
  with tempfile.TemporaryDirectory() as td:
   files={k:Path(td)/(k+'.png') for k in ('left','right','front')}
   for k,v in zip(files,[0,255,255]):
    im=Image.new('RGBA',(7,5),(v,v,v,0));im.putpixel((2,3),(44,61,72 if k=='front' else 41,255));im.save(files[k])
   self.assertEqual(unique_sources(files,list(files)),['front'])
   with self.assertRaises(ValueError):require_distinct_photos(files.values())
 def test_canvas_size_is_part_of_pixel_identity(self):
  with tempfile.TemporaryDirectory() as td:
   a,b=[Path(td)/p for p in ('a.png','b.png')]
   Image.new('RGB',(3,5),'white').save(a);Image.new('RGB',(5,3),'white').save(b)
   self.assertNotEqual(visible_id(a),visible_id(b))
