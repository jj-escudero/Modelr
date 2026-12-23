"""Experimental continuation of narrow painted bands across small gaps.
Require two locally persistent ends, a continuous guide between them and an edge
beside that guide. Reject depth discontinuities along the bridge. No colour labels."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from material_vote import rgb,sample,weights,keys
import argparse,json
def detect(old,ref,depth,valid,narrow=False,occluder=False):
 best=np.zeros(depth.shape,'f');dst=old.copy()
 # Softened samples are less sensitive to drawn linework or a single specular pixel.
 smooth=lambda im:nd.gaussian_filter(im,(.85,.85,0))
 a,b=smooth(old),smooth(ref)
 for radius in (4,7,10,14):
  for ang in np.arange(12)*np.pi/12:
   axis=np.array([np.sin(ang),np.cos(ang)])
   def at(im,t,side=0):
    v=np.rint(axis*t+np.array([-axis[1],axis[0]])*side).astype(int)
    return np.roll(im,(-v[0],-v[1]),(0,1))
   left=at(a,-radius);right=at(a,radius);col=(left+right)*.5
   error=np.max(abs(left-right),axis=-1);diff=a-col;contrast=np.max(abs(diff),axis=-1)
   ok=valid&(contrast>48)&(error<23)
   # Ends must extend beyond the putative gap. Test path visibility, depth curvature and guide continuity.
   ok&=(abs(at(a,-radius-2)-left).max(-1)<26)&(abs(at(a,radius+2)-right).max(-1)<26)
   guide_err=np.zeros_like(best)
   for t in [-radius,-radius//2,0,radius//2,radius]:
    ok&=at(valid,t)
    guide_err=np.maximum(guide_err,abs(at(b,t)-b).max(-1))
   ok&=(guide_err<27)
   zl=at(depth,-radius);zr=at(depth,radius)
   ok&=(abs(depth-(zl+zr)*.5)<.013)&(abs(zl-zr)<.04)
   # A legitimate band has at least one nearby parallel boundary; verify that both
   # the guide and the existing ends contrast in the same direction with that flank.
   side_score=np.zeros_like(best);opposite=[np.zeros_like(best),np.zeros_like(best)];occlusion=np.zeros_like(best)
   for width in (4,8):
    for side in (-width,width):
     shoulder=(at(a,-radius,side)+at(a,radius,side))*.5
     shoulder_ref=(at(b,-radius,side)+at(b,radius,side))*.5
     da=(shoulder-col).mean(-1);db=(shoulder_ref-b).mean(-1)
     good=(da*db>0)&(da*diff.mean(-1)>0)&at(valid,0,side)
     side_score=np.maximum(side_score,np.minimum(abs(da),abs(db))*good)
     if narrow or occluder:
      # Verify the same strip wall persists independently at both ends. A
      # broad patch near an unrelated edge is not evidence of a narrow band.
      signed=np.sign(diff.mean(-1))
      l0=(at(a,-radius,side)-left).mean(-1)*signed
      r0=(at(a,radius,side)-right).mean(-1)*signed
      lg=(at(b,-radius,side)-at(b,-radius)).mean(-1)*signed
      rg=(at(b,radius,side)-at(b,radius)).mean(-1)*signed
      value=np.minimum.reduce([l0,r0,lg,rg])
      which=int(side>0);opposite[which]=np.maximum(opposite[which],value)
      if occluder:
       # On an occluded boundary the second strip wall may be invisible.
       # Accept this explanation only on the far surface, not on the occluder.
       near=np.maximum(at(depth,0,-side*1.5),at(depth,0,-side*2))
       occupied=at(valid,0,-side*2) | at(valid,0,-side*1.5)
       # Raw silhouette background is zero in camera maps, never a depth witness.
       closer=(near<-.1)&(near-depth>.030)&occupied
       occlusion=np.maximum(occlusion,good*closer*np.minimum(abs(da),abs(db)))
   if occluder:ok&=occlusion>20
   if narrow:
    strong=np.maximum(*opposite);weak=np.minimum(*opposite)
    ok&=(strong>19)&(weak>6)
   score=ok*np.clip((contrast-38)/45,0,1)*np.clip((side_score-14)/27,0,1)*np.clip((33-guide_err)/22,0,1)*(1-error/40)
   wins=score>best;best[wins]=score[wins];dst[wins]=col[wins]
 # Require a resolved patch, not an isolated single noisy crossing.
 labs,_=nd.label(best>.18);areas=np.bincount(labs.ravel());best*=((areas[labs]>=5)&(labs>0))
 return dst,best
def bounded_growth(old,ref,depth,valid,dst,confidence,norm=None):
 # Extend ONLY from a two-ended witness. Track its initial colour and reference so
 # successive, individually small steps cannot leak gradually into another material.
 h,w=valid.shape
 sy,sx=np.where(confidence>.21)
 if not len(sy):return dst,confidence
 ids=np.full((h,w),-1,'i4');ids[sy,sx]=np.arange(len(sy))
 seed=confidence[sy,sx].copy(); donor=dst[sy,sx].copy()
 old0=old[sy,sx];ref0=ref[sy,sx];norm0=norm[sy,sx] if norm is not None else None
 best=confidence.copy();newdst=dst.copy()
 for step in range(7):
  prev=ids.copy();prev_score=best.copy()
  for dy,dx in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,1),(-1,1),(1,-1)]:
   shifted=np.roll(prev,(dy,dx),(0,1));oy,ox=np.where((shifted>=0)&valid)
   tags=shifted[oy,ox];py=(oy-dy)%h;px=(ox-dx)%w
   olderr=np.max(abs(old[oy,ox]-old0[tags]),axis=1)
   referr=np.max(abs(ref[oy,ox]-ref0[tags]),axis=1)
   radius=np.hypot(sy[tags]-oy,sx[tags]-ox)
   dz=abs(depth[oy,ox]-depth[py,px])
   ok=(olderr<44)&(referr<27)&(radius<=7)&(dz<.006)
   if norm0 is not None:
    dot=(norm[oy,ox]*norm0[tags]).sum(-1)
    ok&=dot>.64
   score=seed[tags]*(1-.035*radius)*np.clip(1-olderr/90,0,1)*np.clip(1-referr/63,0,1)
   take=ok&(score>best[oy,ox])
   ty,tx,tag=oy[take],ox[take],tags[take]
   ids[ty,tx]=tag;best[ty,tx]=score[take];newdst[ty,tx]=donor[tag]
 return newdst,best
def main(cams,out,job=None,base=None,views=None,grow=False,narrow=False,occluder=False):
 out.mkdir(exist_ok=False);stats={}
 if job:
  atlas=rgb(base);idx=np.fromfile(job/'index.bin','i4');src=atlas.reshape(-1,3)[idx];best=np.zeros(len(idx),'f');target=src.copy()
 for i,k in enumerate(keys):
  if views and k not in views:continue
  if not (cams/f'{k}-ref.png').exists():continue
  ref=rgb(cams/f'{k}-ref.png');old=rgb(cams/f'{k}-albedo.png');uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);z=uv[:,:,2]
  valid=(uv[:,:,3]>0)&(np.asarray(Image.open(cams/f'{k}-mask.png').convert('L'))>245)
  valid=nd.distance_transform_edt(valid & ((nd.maximum_filter(z,3)-nd.minimum_filter(z,3))<.035))>1.5
  dst,c=detect(old,ref,z,valid,narrow,occluder)
  if grow:
   norm=None
   if job:
    norm=np.fromfile(job/f'view{i}.bin','f').reshape(512,512,8)[:,:,3:6]
    norm=norm/np.maximum(np.linalg.norm(norm,axis=-1,keepdims=True),1e-8)
   dst,c=bounded_growth(old,ref,z,valid,dst,c,norm)
  stats[k]=int((c>0).sum())
  Image.fromarray((c*255).astype('B')).save(out/f'{k}-mask.png')
  Image.fromarray((old+(dst-old)*np.clip(2*c,0,1)[:,:,None]).round().astype('B')).save(out/f'{k}-proposal.png')
  if not job:continue
  y,x,w=np.fromfile(job/f'obs{i}.bin','f').reshape(-1,3).T;yi=y.round().astype(int).clip(0,511);xi=x.round().astype(int).clip(0,511)
  face=np.power(np.maximum(w/weights[i],0),1/6)
  projection=np.clip((face-.35)/.42,0,1) if grow else w/weights[i]
  s=projection*c[yi,xi]*(abs(src-old[yi,xi]).max(-1)<32)
  win=s>best;best[win]=s[win];target[win]=dst[yi[win],xi[win]]
 if job:
  atlas.reshape(-1,3)[idx]=src+np.clip(best*2.7,0,1)[:,None]*(target-src)
  Image.fromarray(atlas.round().astype('B')).save(out/'albedo.png')
  for k in keys:
   uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);im=sample(atlas,uv[:,:,1]*2047,uv[:,:,0]*2047);im[uv[:,:,3]==0]=255
   Image.fromarray(im.round().astype('B')).save(out/f'{k}-albedo.png')
 (out/'metrics.json').write_text(json.dumps(stats))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['cams','out']:p.add_argument(k,type=Path)
 for k in ['job','base']:p.add_argument('--'+k,type=Path)
 p.add_argument('--views',nargs='+')
 p.add_argument('--grow',action='store_true')
 p.add_argument('--narrow',action='store_true')
 p.add_argument('--occluder',action='store_true')
 main(**vars(p.parse_args()))
