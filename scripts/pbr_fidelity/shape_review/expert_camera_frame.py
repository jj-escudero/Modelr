"""Discrete proper rotations of the six native Paint cameras. No image synthesis.
All stacks have shape [6,H,W,...], square images; order: front,left,back,right,top,bottom.
Matrix convention: column vectors in MeshRender's normalized INTERNAL world, p'=R @ p.
For NumPy row-vector arrays use p @ R.T. No glTF-axis conversion belongs here.
"""
from dataclasses import dataclass
import argparse,json
from pathlib import Path
import numpy as np
VIEWS=('front','left','back','right','top','bottom')
ANGLES=((0,0),(0,90),(0,180),(0,270),(90,0),(-90,180))
def camera_axes(elev,azim,snap=True):
 # MeshRender.mvMatrix: compute at the pole in floating point BEFORE rounding
 # so the specified azimuth defines pole roll, just as in Swift.
 er,ar=np.deg2rad([-elev,azim+90]);eye=np.array([np.cos(er)*np.cos(ar),np.cos(er)*np.sin(ar),np.sin(er)])
 unit=lambda x:x/np.linalg.norm(x)
 z=unit(eye);right=unit(np.cross(-z,[0.,0.,1.]));up=unit(np.cross(right,-z))
 raw=np.stack([right,up,z]);return np.rint(raw).astype('i1') if snap else raw
C=np.stack([camera_axes(*pair) for pair in ANGLES])
ROT90=np.array([[0,1,0],[-1,0,0],[0,0,1]],dtype='i1') # column,row,z in raster array; np.rot90
@dataclass(frozen=True)
class Frame:
 donor:str
 R:np.ndarray
 source:tuple # source index for each canonical destination
 turns:tuple # np.rot90 applied to source array to obtain canonical destination
def frame(donor):
 i=VIEWS.index(donor);r=C[0].T@C[i];src=[];turns=[]
 for dst in C:
  matches=[(j,k) for j,a in enumerate(C) for k in range(4) if np.array_equal(dst@r@a.T,np.linalg.matrix_power(ROT90,k))]
  if len(matches)!=1:raise RuntimeError('invalid native camera basis')
  j,k=matches[0];src.append(j);turns.append(k)
 return Frame(donor,r,tuple(src),tuple(turns))
def check(stack):
 a=np.asarray(stack)
 if a.ndim<3 or len(a)!=6 or a.shape[1]!=a.shape[2]:raise ValueError('expected [6,H,H,...]')
 return a
def to_front(stack,donor):
 """Prior RGB, latent NHWC, scalar masks, or any view-aligned payload without world axes."""
 a=check(stack);f=frame(donor);return np.stack([np.rot90(a[j],k,axes=(0,1)) for j,k in zip(f.source,f.turns)])
def from_front(stack,donor):
 """Undo spatial/vista changes on outputs (RGB etc.). Does not rotate world-vector channels."""
 a=check(stack);f=frame(donor);dst=[None]*6
 for i,(j,k) in enumerate(zip(f.source,f.turns)):dst[j]=np.rot90(a[i],-k,axes=(0,1))
 return np.stack(dst)
def vector_channels(a,r,hit):
 # Both encodings affine around 0.5. Signed channel permutation, NOT matrix
 # arithmetic on the white background; exact channel copies where sign is positive.
 channels=abs(r).argmax(1);out=a[...,channels].copy()
 for j in range(3):
  if r[j,channels[j]]<0:out[...,j]=1-out[...,j]
 return np.where(hit[...,None],out,np.ones((),dtype=a.dtype))
def controls_to_front(position,normal,donor,hit=None):
 p=check(position);n=check(normal)
 if p.ndim!=4 or p.shape[-1]!=3 or n.shape!=p.shape:raise ValueError('expected matching encoded HWC positions/normals')
 if hit is None:hit=~np.all(p==1,axis=-1) # white triple outside normalized mesh sphere
 else:
  hit=np.asarray(hit)
  if hit.dtype!=bool or hit.shape!=p.shape[:-1]:raise ValueError('bad native hit mask')
 r=frame(donor).R;return to_front(vector_channels(p,r,hit),donor),to_front(vector_channels(n,r,hit),donor)
def verify_job(job):
 rep={}
 for i,(s,c) in enumerate(zip(VIEWS,C)):
  v=np.memmap(job/f'view{i}.bin','<f4','r',shape=(512,512,8));y,x=np.where(v[...,7]>0)
  p=v[y,x,:3].astype('d');z=v[y,x,6];xy=np.stack((x,y),1);rows={}
  base=p@camera_axes(*ANGLES[i],snap=False).T
  basepix=base[:,:2]*(511/1.2)+255.5
  rows['identity_cache_residual']=dict(max_pixels=float(np.max(abs(basepix-xy))),max_depth=float(np.max(abs(base[:,2]-1.45-z))))
  for donor in VIEWS:
   f=frame(donor);dst=f.source.index(i);k=f.turns[dst];zxy=(p@f.R.T)@camera_axes(*ANGLES[dst],snap=False).T
   expected=(basepix-255.5)@np.linalg.matrix_power(ROT90,k)[:2,:2].T+255.5
   pix=np.max(abs(zxy[:,:2]*(511/1.2)+255.5-expected));dep=np.max(abs(zxy[:,2]-base[:,2]))
   rows[donor]=dict(max_pixels=float(pix),max_depth=float(dep),hits=len(x))
   if pix>=.1 or dep>=.1*1.2/511:raise ValueError((s,donor,rows[donor]))
  rep[s]=rows
 return rep
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('jobs',type=Path,nargs='*');parser.add_argument('--json',type=Path);args=parser.parse_args()
 doc={'table':{v:dict(source=[VIEWS[i] for i in frame(v).source],quarterTurns=frame(v).turns,R=frame(v).R.tolist()) for v in VIEWS},'cases':{str(j):verify_job(j) for j in args.jobs}}
 if args.json:
  with args.json.open('x') as out:json.dump(doc,out,indent=2)
 else:print(json.dumps(doc,indent=2))
