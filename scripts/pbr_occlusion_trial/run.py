"""Experimental, offline PBR albedo correction; no changes to the engine or source assets."""
import argparse, subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree

def correct_view(image, geometry):
    z=geometry[:,:,6]; visible=geometry[:,:,7]>0
    normals=geometry[:,:,3:6].copy()
    normals/=np.maximum(1e-8,np.linalg.norm(normals,axis=-1,keepdims=True))
    size=len(z); ratio=size/512; radius=max(1,round(4*ratio))
    near_depth=nd.maximum_filter(np.where(visible,z,-100),size=radius*2+1)
    suspect=visible & (near_depth-z>.042)
    clean=visible & ~suspect & (nd.distance_transform_edt(visible)>1.5*ratio)
    y,x=np.where(suspect); dy,dx=np.where(clean)
    if not len(y) or len(dy)<12:return image.copy()
    def features(yy,xx):return np.c_[yy/ratio,xx/ratio,z[yy,xx]*650,normals[yy,xx]*4]
    ds,ids=cKDTree(features(dy,dx)).query(features(y,x),k=12)
    donors=image[dy[ids],dx[ids]];median=np.median(donors,axis=1)
    spread=np.median(np.linalg.norm(donors-median[:,None],axis=-1),axis=1)
    difference=np.linalg.norm(image[y,x]-median,axis=-1)
    alpha=np.clip((difference-20-2*spread)/25,0,1)*np.clip((45-ds[:,0])/15,0,1)
    out=image.copy();out[y,x]+=alpha[:,None]*(median-image[y,x]);return out

def finish(work,base,*,material=None,sheets=None):
    def rgb(name):return np.asarray(Image.open(work/name).convert('RGB'),dtype=np.float32)
    current=np.clip(base+rgb('bake1.png')-rgb('bake0.png'),0,255)
    ids=np.fromfile(work/'index.bin',np.int32)
    xyz=np.fromfile(work/'pos.bin',np.float32).reshape(-1,3)
    normals=np.fromfile(work/'nrm.bin',np.float32).reshape(-1,3)
    normals/=np.maximum(1e-8,np.linalg.norm(normals,axis=1,keepdims=True))
    known=np.fromfile(work/'coverage.bin',np.uint8)[ids]>0
    cur=current.reshape(-1,3)[ids];original=base.reshape(-1,3)[ids]
    changed=(np.linalg.norm(cur-original,axis=1)>18)&known
    missing_mask=~known
    if material is not None:
        applied,colors=material
        current[applied]=colors
        # These estimates already used the corrected evidence on their own
        # connected surface. Do not mix in a second, ambient-distance donor.
        missing_mask &= ~applied.ravel()[ids]
    missing=np.flatnonzero(missing_mask)
    out=current.copy()
    if changed.any() and len(missing) and known.sum()>=80:
        # Both the changed witness that unlocks this fallback and all color
        # donors must belong to the receiver's sheet. Spatial proximity alone
        # is ambiguous even for two surfaces with identical shading normals.
        if sheets is not None:
            sheets=np.asarray(sheets)
            if sheets.shape!=ids.shape or sheets.dtype.kind not in 'iu':
                raise ValueError('invalid native surface sheet labels')
        feat=np.c_[xyz,normals*.013]
        if sheets is None:
            groups=[(np.flatnonzero(changed),np.flatnonzero(known),missing)]
        else:
            # Sort each receiver list once. Re-scanning a multi-million-texel
            # atlas once per disconnected fragment is quadratic on mesh soups.
            def by_sheet(index):
                order=np.argsort(sheets[index],kind='stable')
                ordered=index[order];keys=sheets[ordered]
                starts=np.r_[0,np.flatnonzero(np.diff(keys))+1,len(keys)]
                return {int(keys[a]):ordered[a:b] for a,b in zip(starts[:-1],starts[1:])
                        if b>a and keys[a]>=0}
            w,d,t=(by_sheet(ix) for ix in (np.flatnonzero(changed),np.flatnonzero(known),missing))
            groups=((w[k],d[k],t[k]) for k in sorted(w.keys()&d.keys()&t.keys()) if len(d[k])>=80)
        for witness,donors,dst in groups:
            nearby=cKDTree(xyz[witness]).query(xyz[dst])[0]<.023
            repair=dst[nearby];tree=cKDTree(feat[donors])
            for batch in np.array_split(repair,max(1,len(repair)//3000)):
                if not len(batch):continue
                ds,k=tree.query(feat[batch],k=80);colors=cur[donors[k]]
                med=np.median(colors,axis=1)
                spread=np.median(np.linalg.norm(colors-med[:,None],axis=-1),axis=1)
                gap=np.linalg.norm(cur[batch]-med,axis=-1)
                alpha=np.clip((gap-14-spread*1.35)/18,0,1)*np.clip((.032-ds[:,0])/.012,0,1)
                out.reshape(-1,3)[ids[batch]]=cur[batch]+alpha[:,None]*(med-cur[batch])
        surface=np.zeros(base.shape[:2],bool);surface.ravel()[ids]=True
        d,nearest=nd.distance_transform_edt(~surface,return_indices=True)
        pad=(d>0)&(d<max(2,round(10*len(base)/2048)))
        out[pad]+=(out-current)[tuple(nearest[:,pad])]
    Image.fromarray(out.clip(0,255).round().astype(np.uint8)).save(work/'candidate.png')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['helper','mesh','views','base','work']:parser.add_argument('--'+key,type=Path,required=True)
    opt=parser.parse_args(); work=opt.work.resolve()
    base=np.array(Image.open(opt.base).convert('RGB'),dtype=np.float32)
    sheet=Image.open(opt.views).convert('RGB'); n=sheet.height
    if sheet.width!=6*n or base.shape[0]!=base.shape[1]:parser.error('Expected 6×1 square views and a square matching UV atlas')
    work.mkdir(parents=True,exist_ok=False)
    for folder in ['original','corrected']:(work/folder).mkdir()
    def invoke(mode):subprocess.run([str(opt.helper.resolve()),mode,str(opt.mesh.resolve()),str(work),str(n),str(len(base))],check=True)
    invoke('prepare')
    for i in range(6):
        tile=sheet.crop((i*n,0,(i+1)*n,n));tile.save(work/'original'/f'{i}.png')
        geo=np.fromfile(work/f'view{i}.bin',np.float32).reshape(n,n,8)
        out=correct_view(np.array(tile,dtype=float),geo)
        Image.fromarray(out.round().astype(np.uint8)).save(work/'corrected'/f'{i}.png')
    invoke('bake');finish(work,base)
if __name__=='__main__':main()
