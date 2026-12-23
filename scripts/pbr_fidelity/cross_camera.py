"""Experimental reference consensus on the *same 3D point* seen by orthogonal cameras.
Agreement of left and right pictures of opposite surfaces is not evidence here."""
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from PIL import Image
from material_vote import rgb,sample,keys
import argparse,json
E=[0,0,0,0,90,-90];A=[0,90,180,270,0,180]
def axes(i):
 az=np.deg2rad(A[i]+90);el=np.deg2rad(-E[i]);n=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
 x=np.array([-np.sin(az),np.cos(az),0]);return np.stack([x,np.cross(n,x),n]).astype('f')
def cast(cams):
 views=[]
 for i,k in enumerate(keys):
  if not (cams/f'{k}-ref.png').exists():continue
  uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4); y,x=np.indices((512,512),dtype='f')
  m=uv[:,:,3]>0;z=uv[:,:,2];R=axes(i)
  p=np.stack([(x/511-.5)*1.2,(y/511-.5)*1.2,z+1.45],axis=-1)@R
  # Local geometric normals, never crossing a depth jump.
  ny,nx=np.gradient(p,axis=(0,1));normal=-np.cross(nx,ny);normal/=np.linalg.norm(normal,axis=-1,keepdims=True).clip(1e-8)
  ref=rgb(cams/f'{k}-ref.png');old=rgb(cams/f'{k}-albedo.png')
  mr=np.array(Image.open(cams/f'{k}-mask.png').convert('L'))>242
  stable=nd.distance_transform_edt(m&mr&((nd.maximum_filter(z,3)-nd.minimum_filter(z,3))<.020))>2
  # Shrink evidence at registration-sensitive material boundaries.
  lo=np.stack([nd.minimum_filter(ch,7) for ch in ref.transpose(2,0,1)],axis=-1)
  hi=np.stack([nd.maximum_filter(ch,7) for ch in ref.transpose(2,0,1)],axis=-1)
  stable&=(hi-lo).max(-1)<35
  views.append(dict(i=i,k=k,p=p,z=z,R=R,stable=stable,ref=ref,old=old,n=normal))
 return views
def estimate(pos,n,orig,views):
 # Compute camera projections in chunks to keep memory bounded.
 count=len(pos);best=np.zeros(count,'f');proposal=orig.copy();samples=[];veto=np.zeros(count,bool)
 def chr(a):return a-a.mean(-1,keepdims=True)
 origc=chr(orig);so=np.ptp(orig,axis=1)
 for v in views:
  R=v['R'];cam=pos@R.T;xx=(cam[:,0]/1.2+.5)*511;yy=(cam[:,1]/1.2+.5)*511
  y=yy.round().astype(int).clip(0,511);x=xx.round().astype(int).clip(0,511)
  # Screen-derived normals above match native UV orientation: only front-facing observations vote.
  face=-(n@R[2]);depth=cam[:,2]-1.45
  ok=(xx>=0)&(xx<=511)&(yy>=0)&(yy<=511)&v['stable'][y,x]&(abs(depth-v['z'][y,x])<.006)&(face>.30)
  ref=v['ref'][y,x];rc=chr(ref);sat=np.ptp(ref,axis=-1)
  delta=np.linalg.norm(rc-origc,axis=-1)
  # Require two distinguishable pigments, not a slight drift across a hue bin.
  attenuation=(so>48)&(sat<np.minimum(32,.45*so))
  gain=(sat>52)&(so<np.minimum(32,.45*sat))
  near=np.sum(rc*origc,axis=-1)/(np.linalg.norm(rc,axis=-1)*np.linalg.norm(origc,axis=-1)).clip(1e-3)
  hue=(so>48)&(sat>48)&(near<.4)
  support=ok&(delta>34)&(attenuation|gain|hue)
  # A directly observed guide supporting the original family blocks a contested correction.
  veto|=ok&(face>.48)&(delta<16)&(abs(orig.mean(-1)-ref.mean(-1))<48)
  samples.append((v['i'],ref,rc,support,face))
 for j,(i,r,c,yes,face) in enumerate(samples):
  for k,r2,c2,yes2,face2 in samples[:j]:
   if abs(axes(i)[2]@axes(k)[2])>.25:continue
   good=yes&yes2&~veto&(abs(c-c2).max(-1)<18)&(abs(r.mean(-1)-r2.mean(-1))<32)
   score=np.minimum(face,face2)*good
   take=score>best
   proposal[take]=(r[take]*face[take,None]+r2[take]*face2[take,None])/(face[take,None]+face2[take,None])
   best[take]=score[take]
 return proposal,best
def main(cams,out,job=None,base=None):
 out.mkdir(exist_ok=False);views=cast(cams);stats={}
 for v in views:
  k=v['k'];m=v['stable'];p,s=estimate(v['p'][m],v['n'][m],v['old'][m],views)
  pred=v['old'].copy();pred[m]=v['old'][m]+np.clip((s-.30)/.18,0,1)[:,None]*(p-v['old'][m])
  Image.fromarray(pred.round().astype('B')).save(out/f'{k}-proposal.png')
  mask=np.zeros(m.shape,'B');mask[m]=(s*255).astype('B');Image.fromarray(mask).save(out/f'{k}-mask.png')
  stats[k]=int((s>0).sum())
 if job:
  atlas=rgb(base);idx=np.fromfile(job/'index.bin','i4');pos=np.fromfile(job/'pos.bin','f').reshape(-1,3)
  normals=np.fromfile(job/'nrm.bin','f').reshape(-1,3);normals/=np.maximum(np.linalg.norm(normals,axis=-1,keepdims=True),1e-8)
  for start in range(0,len(idx),100000):
   sl=slice(start,start+100000);old=atlas.reshape(-1,3)[idx[sl]];p,s=estimate(pos[sl],normals[sl],old,views)
   atlas.reshape(-1,3)[idx[sl]]=old+np.clip((s-.30)/.18,0,1)[:,None]*(p-old)
  Image.fromarray(atlas.round().astype('B')).save(out/'albedo.png')
  for v in views:
   k=v['k'];uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4)
   im=sample(atlas,uv[:,:,1]*2047,uv[:,:,0]*2047);im[uv[:,:,3]==0]=255
   Image.fromarray(im.round().astype('B')).save(out/f'{k}-albedo.png')
 (out/'metrics.json').write_text(json.dumps(stats))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['cams','out']:p.add_argument(k,type=Path)
 for k in ['job','base']:p.add_argument('--'+k,type=Path)
 main(**vars(p.parse_args()))
