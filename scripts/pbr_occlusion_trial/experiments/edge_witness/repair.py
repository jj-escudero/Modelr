"""Offline repair from retained, bake-aligned decoder views and projection caches."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import real_strict, post4, post5, evidence_geo

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('geometry','observations','mesh','color','mr','color-sheet','mr-sheet','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args()
    rd=lambda f: np.array(Image.open(f).convert('RGB'),dtype=np.float32)
    color=rd(a.color)
    if color.shape!=(2048,2048,3) or Image.open(a.mr).size!=(2048,2048):
        parser.error('This experiment was validated with 2048-square baked atlases.')
    if any(Image.open(f).size!=(3072,512) for f in (a.color_sheet,a.mr_sheet)):
        parser.error('Expected six bake-aligned 512-square decoder tiles.')
    a.output.mkdir(parents=True,exist_ok=False)
    strict=a.output/'strict.png'
    real_strict.run(a.geometry,a.observations,a.mr_sheet,a.mr,strict)
    ids=np.fromfile(a.geometry/'index.bin',np.int32)
    conf=np.full(color.shape[:2],-1.,np.float32)
    conf.flat[ids]=post4.visibility(a.geometry,ids)
    cov=np.fromfile(a.geometry/'coverage.bin',np.uint8).reshape(conf.shape)
    conf[(conf>=0)&(cov==0)]=0
    data=a.mesh.read_bytes()
    nv,nf=np.frombuffer(data,'<i4',2)
    uv=np.frombuffer(data,'<f4',nv*2,8+nv*24).reshape(-1,2)
    faces=np.frombuffer(data,'<u4',nf*3,8+nv*32).reshape(-1,3)
    fixed=post4.graph_fill(None,faces,uv,color,color,conf,color_pass=True)
    mat=post5.graph_fill(None,faces,uv,fixed.astype('f'),rd(strict),conf)
    for mode,sheet,orig,vals in [('color',a.color_sheet,a.color,fixed),('mr',a.mr_sheet,a.mr,mat)]:
        prop=a.output/('proposal-'+mode+'.png')
        Image.fromarray(vals).save(prop)
        out,counts=evidence_geo.gate(a.geometry,a.observations,Image.open(sheet),orig,prop,mode)
        out.save(a.output/(mode+'.png'))
        print(mode,'direct witnesses, accepted texels:',counts)
if __name__=='__main__':
    main()
