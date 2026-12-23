"""Experimental paired-pigment CLI. Inputs: GLB, real paint job, calibrated 512/1024 cameras, new output."""
from pathlib import Path
import argparse,io,json
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from revisar_modelo import need,mesh_check,camera_check,getmaps
from verify_comparison import read,verify
from material_vote import rgb,sample,keys,weights
from trace_profile import tracks,paired
from guide_lines import detect
from registered_stripe import propose
from export_comparison import export
def collect(cams,job,k):
 uv=np.fromfile(cams/f'{k}.f32','<f4').reshape(512,512,4);ref=rgb(cams/f'{k}-ref.png');mask=np.array(Image.open(cams/f'{k}-mask.png').convert('L'))
 z=uv[...,2];inside=uv[...,3]>0;valid=nd.distance_transform_edt(inside&(mask>245)&((nd.maximum_filter(z,3)-nd.minimum_filter(z,3))<.035))>2
 # Round as in native 512 reprojection, using the job atlas, not an unbound screenshot.
 im=sample(np.array(Image.open(job/'albedo.png').convert('RGB')),uv[...,1]*2047,uv[...,0]*2047).astype('f')
 s,_=detect(ref,im,valid,z,True,True);seeds=(s*255).astype('B')
 return tracks(ref,seeds>56,inside&(mask>150)),seeds
def read_hd(cams,hd,k,job,idx):
 raw=np.fromfile(hd/f'{k}.f32','<f4');need(raw.size==1024**2*4 and np.isfinite(raw).all(),'Cámara HD inválida: '+k);u=raw.reshape(1024,1024,4);ref=rgb(hd/f'{k}-ref.png');mask=np.array(Image.open(hd/f'{k}-mask.png').convert('L'))
 need(ref.shape==(1024,1024,3) and mask.shape==(1024,1024),'Guía HD incompatible')
 base=np.fromfile(cams/f'{k}.f32','<f4').reshape(512,512,4);v=u[::2,::2];fg=base[...,3]>0;hg=v[...,3]>0
 need((fg&hg).sum()/(fg|hg).sum()>.96,'Silueta HD incompatible: '+k)
 inside=nd.distance_transform_edt(fg&hg)>4
 # Compare projected 3D points at BOTH resolutions. A UV from a different island/mesh is not interchangeable.
 yi,xi=np.where(inside);yi,xi=yi[::17],xi[::17];pos=np.fromfile(job/'pos.bin','<f4').reshape(-1,3)
 def lookup(q):
  uv=(q[yi,xi,:2]*2047).round().astype(int);key=uv[:,1]*2048+uv[:,0];ix=np.searchsorted(idx,key).clip(0,len(idx)-1);return ix,idx[ix]==key
 ll,a=lookup(base);hh,b=lookup(v);hit=a&b
 need(len(ll)>20 and hit.mean()>.87 and np.percentile(np.linalg.norm(pos[ll[hit]]-pos[hh[hit]],axis=1),95)<.007,'Posición HD incompatible: '+k)
 delta=abs(ref[::2,::2][inside]-rgb(cams/f'{k}-ref.png')[inside]).mean(1)
 need(np.median(delta)<8 and np.percentile(delta,85)<30,'Guías HD/512 distintas: '+k)
 return u,ref,(u[...,3]>0)&(mask>150)
def run(glb,job,cams,hd,out):
 need(not out.exists() and out.parent.is_dir() and not any(out.resolve().is_relative_to(x.resolve()) for x in (job,cams,hd)),'La salida debe ser nueva y fuera de las capturas')
 mesh_check(glb,job);camera_check(job,cams)
 color,finish=getmaps(*read(glb));base=np.array(Image.open(io.BytesIO(color)).convert('RGB'),dtype='f');mr=np.array(Image.open(io.BytesIO(finish)).convert('RGB'),dtype='f')
 idx=np.fromfile(job/'index.bin','<i4');need(len(idx)>0 and idx.min()>=0 and idx.max()<2048**2 and np.all(np.diff(idx)>0),'Índice UV inválido')
 original=base.reshape(-1,3)[idx];fin=mr.reshape(-1,3)[idx];result=original.copy();claimed=np.zeros(len(idx),bool);conflict=claimed.copy();report={}
 for pair in [('left','right'),('front','back')]:
  if not all((cams/f'{k}-ref.png').is_file() for k in pair):continue
  rows=[collect(cams,job,k) for k in pair];matches=paired(rows[0][0],rows[1][0],512)
  for si,k in enumerate(pair):
   report[k]=dict(candidatos=len(rows[si][0]),resultados=[])
   if not matches:continue
   uv,g,ok=read_hd(cams,hd,k,job,idx);f=lambda im:sample(im,uv[...,1]*2047,uv[...,0]*2047)
   img,m=f(base),f(mr);i=keys.index(k);obs=np.fromfile(job/f'obs{i}.bin','<f4').reshape(-1,3)
   for match in matches:
    # Ambiguous correspondence must not authorise a transfer.
    if any(sum(q[side]==match[side] for q in matches)!=1 for side in (0,1)):continue
    path=np.round(rows[si][0][match[si]]['path'],2)*2+.5
    rr,col,r=propose(path,g,img,m,ok,rows[si][1],obs,original,fin,weights[i]);report[k]['resultados'].append(r)
    if len(rr):
     conflict[rr]|=claimed[rr]&(abs(result[rr]-col).max(1)>4);take=~claimed[rr];result[rr[take]]=col[take];claimed[rr]=True
 result[conflict]=original[conflict];base.reshape(-1,3)[idx]=result.clip(0,255);n=int((original!=result.round().clip(0,255)).any(1).sum())
 out.mkdir();proof={}
 if n:
  outmap=out/'albedo.png';Image.fromarray(base.round().astype('B')).save(outmap);dest=out/'experimental.glb';export(glb,outmap,dest);proof=verify(glb,dest,outmap)
 (out/'informe.json').write_text(json.dumps(dict(texels=n,conflictos=int(conflict.sum()),vistas=report,verificacion=proof),indent=2));print(n)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['glb','job','cams','hd','out']:p.add_argument(name,type=Path)
 try:run(**vars(p.parse_args()))
 except (ValueError,OSError) as exc:raise SystemExit(str(exc))
