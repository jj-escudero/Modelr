"""Private PBR app worker; called with job-owned paths only, no network or downloads."""
from pathlib import Path
import runpy, sys
import numpy as np
from PIL import Image
from run import correct_view, finish

def main(mode,work,refs):
    if mode=='edge':
        directory=Path(__file__).with_name('edge_witness')
        sys.path.insert(0,str(directory))
        sys.argv=['repair','--geometry',str(work),'--observations',str(work),'--mesh',str(work/'mesh.tmesh'),
                  '--color',str(work/'final-color.png'),'--mr',str(work/'final-mr.png'),
                  '--color-sheet',str(work/'decoder-color.png'),'--mr-sheet',str(work/'decoder-mr.png'),
                  '--output',str(work/'edge-result')]
        runpy.run_path(str(directory/'repair.py'),run_name='__main__')
        return
    if mode=='views':
        for i in range(6):
            tile=np.asarray(Image.open(work/f'original{i}.png').convert('RGB'),dtype=float)
            n=len(tile)
            geometry=np.fromfile(work/f'view{i}.bin',np.float32).reshape(n,n,8)
            fixed=correct_view(tile,geometry)
            Image.fromarray(fixed.round().astype(np.uint8)).save(work/f'corrected{i}.png')
        return
    if mode!='atlas':raise ValueError('Unknown PBR stage')
    initial=Image.open(work/'bake0.png').convert('RGB')
    n=initial.width
    ids=np.fromfile(work/'index.bin',np.int32)
    coverage=np.fromfile(work/'coverage.bin',np.uint8).reshape(n,n)!=0
    holes=np.zeros((n,n),dtype=bool)
    holes.ravel()[ids]=~coverage.ravel()[ids]
    base=np.array(initial,dtype=np.float32)
    if holes.any() and coverage.any() and refs:
        Image.fromarray(coverage).save(work/'known.png')
        Image.fromarray(holes).save(work/'holes.png')
        sys.argv=['pbr_material_continuity.py','--mesh',str(work/'mesh.tmesh'),'--albedo',str(work/'bake0.png'),'--covered',str(work/'known.png'),'--holes',str(work/'holes.png'),'--output',str(work/'material'),'--references',*refs]
        runpy.run_path(str(Path(__file__).with_name('pbr_material_continuity.py')),run_name='__main__')
        base=np.asarray(Image.open(work/'material'/'D.png').convert('RGB'),dtype=np.float32)
    finish(work,base)
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]),sys.argv[3:])
