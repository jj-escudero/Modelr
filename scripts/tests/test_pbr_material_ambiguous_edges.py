"""Two intersecting UV charts: a weld may follow an indexed sheet, never branch into another."""
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image


class AmbiguousEdges(unittest.TestCase):
    def test_fill_follows_own_sheet_without_crossing_the_contact(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); n=128
            v=np.array([(0,0,0),(1,0,0),(.5,1,0),(.5,-1,0),
                        (0,0,0),(1,0,0),(.5,0,1),(.5,0,-1)],'<f4')
            faces=np.array([[0,1,2],[1,0,3],[4,5,6],[5,4,7]],'<u4')
            uv=np.array([(4,64),(55,64),(30,12),(30,112),
                         (70,64),(122,64),(96,12),(96,112)],'<f4')/127
            mesh=np.array([8,4],'<i4').tobytes()+v.tobytes()+np.zeros_like(v).tobytes()+uv.tobytes()+faces.tobytes()
            (d/'mesh').write_bytes(mesh)
            yy,xx=np.indices((n,n));known=(xx<62)&(yy<62);holes=~known
            rgb=np.zeros((n,n,3),'B');rgb[:]=[12,26,99];rgb[known]=[208,49,26]
            ref=np.array([[[208,49,26],[12,26,99],[22,92,60],[49,45,46],[171,147,90],
                           [85,30,10],[109,115,137],[255,245,0]]],np.uint8)
            for name,img in [('albedo',rgb),('covered',known),('holes',holes),('ref',ref)]:
                Image.fromarray(img).save(d/(name+'.png'))
            script=Path(__file__).resolve().parents[1]/'pbr_material_continuity.py'
            args=[str(script),'--mesh',str(d/'mesh'),'--references',str(d/'ref.png'),'--output',str(d/'out')]
            for role in ('albedo','covered','holes'):args.extend(['--'+role,str(d/(role+'.png'))])
            with patch.object(sys,'argv',args):solver=runpy.run_path(str(script))
            nodes=solver['subdivision_nodes']
            # Duplicate file under a different name, with arbitrary RGB changes
            # in transparent padding. Distinct views retain their legacy RNG draws.
            rgba=np.full((3,4,4),255,'B');rgba[1,:,:3]=np.arange(12).reshape(4,3);rgba[0,:,3]=0
            Image.fromarray(rgba).save(d/'a.png');rgba[0,:,:3]=1
            Image.fromarray(rgba).save(d/'duplicate.png');rgba[1,2,0]+=1
            Image.fromarray(rgba).save(d/'different.png')
            paths=[d/'a.png',d/'different.png'];sample=solver['material_reference_samples']
            orig=sample(paths);rep=sample([paths[0],d/'duplicate.png',paths[1]])
            self.assertEqual(len(orig),2);self.assertEqual(len(rep),2)
            rng=np.random.default_rng(42)
            for path,actual,with_duplicate in zip(paths,orig,rep):
                data=np.array(Image.open(path));visible=data[:,:,:3][data[:,:,3]>250]
                np.testing.assert_array_equal(actual,visible[rng.choice(len(visible),20000)])
                np.testing.assert_array_equal(actual,with_duplicate)
            im=np.array(Image.open(d/'out/D.png'));edit=(im!=rgb).any(2)
            self.assertTrue((edit&holes&(xx<62)).any())
            self.assertFalse((edit&((xx>64)|known)).any())
            grid=[(i,j)for i in range(5)for j in range(5-i)]
            common=lambda v,f:nodes(v,f,4,grid)[:,grid.index((2,0))]
            a=common(v,faces)
            self.assertEqual(a[0],a[1]);self.assertEqual(a[2],a[3]);self.assertNotEqual(a[1],a[2])
            # Ambiguous split-UV branches with no retained index partner.
            self.assertEqual(len(set(common(v[faces].reshape(-1,3),np.arange(12).reshape(4,3)))),4)
            # Even sharing an actual index pair isn't a unique partner for a four-way edge.
            f=faces.copy();f[f==4]=0;f[f==5]=1
            self.assertEqual(len(set(common(v,f))),4)
