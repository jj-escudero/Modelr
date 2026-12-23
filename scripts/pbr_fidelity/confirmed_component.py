"""Extend a multiply observed pigment correction across the same connected surface.
Uses actual UV seam mates sharing a mesh edge, not nearest neighbours in empty 3D space.
A component also needs distributed one-camera support; conflicting direct views veto."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from material_vote import rgb,sample,keys
from cross_camera import cast
from swap_evidence import family
import argparse,json
def seam_pairs(mesh,T,key):
 words=np.fromfile(mesh,'<u4');nv,nf=map(int,words[:2]);pos=words[2:2+3*nv].reshape(-1,3)
 uv=words[2+6*nv:2+8*nv].view('f').reshape(-1,2);faces=words[2+8*nv:].reshape(-1,3)
 _,physical=np.unique(pos,axis=0,return_inverse=True)
 pending={};L=[];R=[]
 for tri in faces:
  for j in range(3):
   a,b,c=tri[[j,(j+1)%3,(j+2)%3]];pa,pb=int(physical[a]),int(physical[b])
   if pa==pb:continue
   if pa>pb:a,b=b,a;pa,pb=pb,pa
   tag=(pa,pb)
   if tag not in pending:pending[tag]=(a,b,c);continue
   d,e,f=pending.pop(tag)
   if np.allclose(uv[[a,b]],uv[[d,e]],atol=1e-7):continue
   n=max(2,int(max(np.linalg.norm(uv[a]-uv[b]),np.linalg.norm(uv[d]-uv[e]))*T))
   t=(np.arange(n)+.5)/n
   def inner(i,j,k):
    edge=(uv[i,None]*(1-t[:,None])+uv[j,None]*t[:,None])*(T-1)
    v=uv[k]*(T-1)-edge
    point=np.rint(edge+v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)*1.25).astype(int).clip(0,T-1)
    return key[point[:,1],point[:,0]]
   l=inner(a,b,c);r=inner(d,e,f);ok=(l>=0)&(r>=0)
   if ok.any():L.append(l[ok]);R.append(r[ok])
 return (np.concatenate(L),np.concatenate(R)) if L else (np.empty(0,int),np.empty(0,int))
def main(job,cams,base,confirmed,out):
 out.mkdir(exist_ok=False);views=cast(cams);atlas=rgb(base);result=atlas.copy();T=len(atlas)
 idx=np.fromfile(job/'index.bin','i4');pos=np.fromfile(job/'pos.bin','f').reshape(-1,3)
 nn=np.fromfile(job/'nrm.bin','f').reshape(-1,3);nn/=np.linalg.norm(nn,axis=1,keepdims=True).clip(1e-8)
 orig=atlas.reshape(-1,3)[idx];v=rgb(confirmed).reshape(-1,3)[idx];source_family=family(orig)
 sat=np.ptp(orig,axis=1);sat1=np.ptp(v,axis=1);anchors=(sat>46)&(sat1<32)&(sat1<.52*sat)
 plausible=np.zeros(len(idx),'f');counter=np.zeros(len(idx),'f')
 def chr(a):return a-a.mean(-1,keepdims=True)
 for view in views:
  R=view['R'];cam=pos@R.T;xx=(cam[:,0]/1.2+.5)*511;yy=(cam[:,1]/1.2+.5)*511
  y=yy.round().astype(int).clip(0,511);x=xx.round().astype(int).clip(0,511)
  f=-(nn@R[2]);vis=(abs(cam[:,2]-1.45-view['z'][y,x])<.006)&view['stable'][y,x]&(f>.32)
  ref=view['ref'][y,x];satr=np.ptp(ref,axis=-1);diff=abs(chr(ref)-chr(orig)).max(-1)
  plausible=np.maximum(plausible,vis*f*(satr<np.minimum(35,.55*sat))*(diff>18))
  counter=np.maximum(counter,vis*f*(diff<17)*(abs(ref.mean(-1)-orig.mean(-1))<48))
 reports=[]
 for u in range(8):
  seeds=anchors&(source_family==u)
  if seeds.sum()<150:continue
  rows=np.flatnonzero((source_family==u)&(sat>=28))
  key=np.full((T,T),-1,'i4');key.flat[idx[rows]]=np.arange(len(rows))
  l,r=seam_pairs(job/'mesh.tmesh',T,key);lset=[l];rset=[r]
  for l,r in [(key[:-1],key[1:]),(key[:,:-1],key[:,1:])]:
   m=(l>=0)&(r>=0);lset.append(l[m]);rset.append(r[m])
  l=np.concatenate(lset);r=np.concatenate(rset);a,b=rows[l],rows[r]
  good=(np.linalg.norm(pos[a]-pos[b],axis=1)<.008)&(abs(orig[a]-orig[b]).max(-1)<42)&((nn[a]*nn[b]).sum(-1)>.55)
  G=coo_matrix((np.ones(good.sum(),'B'),(l[good],r[good])),shape=(len(rows),len(rows))).tocsr()
  n,cc=connected_components(G,directed=False)
  cnt=np.bincount(cc);ns=np.bincount(cc,weights=seeds[rows],minlength=n)
  for c in np.flatnonzero((cnt>200)&(ns>=50)&(ns>=.035*cnt)):
   points=rows[cc==c];donors=points[seeds[points]];veto=counter[points]>.40;seen=plausible[points]>.4
   if seen.mean()<.35 or veto.mean()>.08:continue
   neutral=np.median(v[donors],axis=0)
   if np.ptp(neutral)>30 or np.mean(abs(v[donors]-neutral).max(-1)<33)<.8:continue
   # Robust local re-colouring: retain the original light/dark variations of the piece.
   lum=orig[points].mean(-1);anchor_lum=np.median(orig[donors].mean(-1))
   new=np.clip(neutral+.70*(lum-anchor_lum).clip(-42,42)[:,None],0,255)
   use=~veto;result.reshape(-1,3)[idx[points[use]]]=new[use]
   reports.append(dict(family=u,texels=len(points),two_view=len(donors),one_view=float(seen.mean()),veto=int(veto.sum())))
 Image.fromarray(result.round().astype('B')).save(out/'albedo.png')
 for k in keys:
  uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);im=sample(result,uv[:,:,1]*2047,uv[:,:,0]*2047);im[uv[:,:,3]==0]=255
  Image.fromarray(im.round().astype('B')).save(out/f'{k}-albedo.png')
 (out/'patches.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['job','cams','base','confirmed','out']:p.add_argument(k,type=Path)
 main(**vars(p.parse_args()))
