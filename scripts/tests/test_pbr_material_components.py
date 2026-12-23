"""Regression: material may cross a UV seam, not a point contact."""
import runpy, sys, tempfile, unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from PIL import Image

class MaterialComponents(unittest.TestCase):
 def test_point_contact_is_not_a_material_donor(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp); n=64
   # Two triangles share a whole geometric edge despite split UV vertices;
   # the third touches the first two only at their origin.
   v=np.array([(0,0,0),(1,0,0),(0,1,0),(0,0,0),(1,0,0),(0,-1,0),(0,0,0),(0,0,1),(-1,0,0)],'<f4')
   uv=np.array([(1,1),(24,1),(1,24),(36,1),(60,1),(36,24),(1,36),(24,36),(1,60)],'<f4')/63
   (p/'mesh').write_bytes(np.array([9,3],'<i4').tobytes()+v.tobytes()+np.zeros_like(v).tobytes()+uv.tobytes()+np.arange(9,dtype='<u4').tobytes())
   rgb=np.zeros((n,n,3),np.uint8); rgb[:26,:26]=[210,40,25]
   known=np.zeros((n,n),np.uint8);known[:26,:26]=255
   holes=np.zeros_like(known);holes[:25,36:61]=255;holes[36:61,:25]=255
   for name,im in [('rgb',rgb),('known',known),('holes',holes)]:Image.fromarray(im).save(p/(name+'.png'))
   script=Path(__file__).resolve().parents[1]/'pbr_material_continuity.py'
   args=[str(script),'--mesh',str(p/'mesh'),'--albedo',str(p/'rgb.png'),'--references',str(p/'rgb.png'),'--covered',str(p/'known.png'),'--holes',str(p/'holes.png'),'--output',str(p/'out')]
   with patch.object(sys,'argv',args):
    build=runpy.run_path(str(script))['subdivision_nodes']
   # Two overlapping faces on the SAME connected sheet, sharing a reversed
   # geometric edge. Distinct interior samples and different edges coincide.
   folded=np.array([(0,0,0),(1,0,0),(0,2,0),(1,0,0),(0,0,0),(0,1,0)])
   ij=[(i,j) for i in range(7) for j in range(7-i)]
   nodes=build(folded,np.arange(6).reshape(2,3),6,ij)
   self.assertEqual(nodes[0,ij.index((1,0))],nodes[1,ij.index((5,0))])
   self.assertNotEqual(nodes[0,ij.index((1,1))],nodes[1,ij.index((3,2))])
   self.assertNotEqual(nodes[0,ij.index((0,1))],nodes[1,ij.index((4,2))])
   out=np.array(Image.open(p/'out/D.png'))
   np.testing.assert_array_equal(out[5,40],[210,40,25])
   np.testing.assert_array_equal(out[40,5],[0,0,0])
   np.testing.assert_array_equal(out[known!=0],rgb[known!=0])

if __name__=='__main__':unittest.main()
