"""Extend a supported swap to a connected piece of the *same* original material.
UV adjacency alone is insufficient. Edges must also be neighbours in 3D, share a
material family, and have similar original colour. Each connected patch may abstain."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from material_vote import rgb,sample,keys
from swap_evidence import evidence,family
from ast import literal_eval
import argparse,json
def main(job,cams,base,proposal,out):
 out.mkdir(exist_ok=False);original=rgb(base);result=rgb(proposal)
 idx=np.fromfile(job/'index.bin','i4');pos=np.fromfile(job/'pos.bin','f').reshape(-1,3)
 h,w=original.shape[:2];src=original.reshape(-1,3)[idx];v=result.reshape(-1,3)[idx];a,b=family(src),family(v)
 record={}
 for pair in evidence(cams)['confirmed']:
  u,n=literal_eval(pair)
  if u>=8 or n<8:continue # propagation only where hue identifies a distinctive source material
  selected=np.flatnonzero((a==u)&(np.ptp(src,axis=1)>50));key=np.full((h,w),-1,'i4');key.flat[idx[selected]]=np.arange(len(selected))
  edges=[];ends=[]
  for l,r in [(key[:-1],key[1:]),(key[:,:-1],key[:,1:])]:
   ok=(l>=0)&(r>=0);i=l[ok];j=r[ok];s,t=selected[i],selected[j]
   ok=(np.linalg.norm(pos[s]-pos[t],axis=1)<.009)&(abs(src[s]-src[t]).max(-1)<40)
   edges.extend(i[ok]);ends.extend(j[ok])
  G=coo_matrix((np.ones(len(edges),'B'),(edges,ends)),shape=(len(selected),)*2).tocsr()
  count,cl=connected_components(G,directed=False)
  touched=[]
  for c in np.flatnonzero(np.bincount(cl,minlength=count)>=80):
   rows=selected[cl==c]
   take=(np.ptp(v[rows],axis=1)<.36*np.ptp(src[rows],axis=1))&(np.ptp(v[rows],axis=1)<32)
   if take.mean()<.35 or take.sum()<30:continue
   donors=rows[take];center=np.median(v[donors],axis=0)
   if np.ptp(center)>28 or np.mean(abs(v[donors]-center).max(-1)<32)<.75:continue
   other=rows[~take]; contrast=np.clip(src[other].mean(-1)-np.median(src[donors].mean(-1)),-38,38)
   result.reshape(-1,3)[idx[other]]=np.clip(center+contrast[:,None],0,255)
   touched.append([len(rows),int(take.sum()),len(other)])
  record[pair]=touched
 Image.fromarray(result.round().astype('B')).save(out/'albedo.png')
 for k in keys:
  uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);im=sample(result,uv[:,:,1]*2047,uv[:,:,0]*2047);im[uv[:,:,3]==0]=255
  Image.fromarray(im.round().astype('B')).save(out/f'{k}-albedo.png')
 (out/'patches.json').write_text(json.dumps(record))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['job','cams','base','proposal','out']:p.add_argument(k,type=Path)
 main(**vars(p.parse_args()))
