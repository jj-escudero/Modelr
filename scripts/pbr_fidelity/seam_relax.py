"""Experimental local relaxation of blend-weight discontinuities. Eligibility comes
from actual observations, never a named part or camera ROI. On validated sparse
Paint bake, diffuse within a narrow verified material strip, not across the whole atlas."""
from pathlib import Path
import numpy as np,json,argparse
from scipy import ndimage as nd
from PIL import Image
from confirmed_component import seam_pairs
from material_vote import rgb,sample
def main(job,base,out,evidence_base=None):
 out.mkdir(exist_ok=False);idx=np.fromfile(job/'index.bin','i4');N=len(idx);tex=rgb(base);T=len(tex);cur=tex.reshape(-1,3)[idx]
 b=rgb(job/'bake0.png').reshape(-1,3)[idx];pos=np.fromfile(job/'pos.bin','f').reshape(-1,3);nn=np.fromfile(job/'nrm.bin','f').reshape(-1,3)
 assert T==2048 and nn.shape==(N,3);key=np.full((T,T),-1,'i4');key.flat[idx]=np.arange(N)
 sl,sr=seam_pairs(job/'mesh.tmesh',T,key)
 cols=np.zeros((N,6,3),'B');W=np.zeros((N,6),'f');smooth=np.zeros((N,6),bool);dec=rgb(job/'decoder-color.png')
 for i in range(6):
  y,x,w=np.memmap(job/f'obs{i}.bin','f',mode='r').reshape(-1,3).T;visible=w>0;W[:,i]=w
  im=dec[:,512*i:512*(i+1)];cols[visible,i]=sample(im,y[visible],x[visible]).clip(0,255).round()
  val=im.mean(2);field=nd.maximum_filter(val,5)-nd.minimum_filter(val,5)
  smooth[visible,i]=field[y[visible].round().astype(int).clip(0,511),x[visible].round().astype(int).clip(0,511)]<16
 mix=W/W.sum(1,keepdims=True).clip(1e-10)
 evidence=rgb(evidence_base).reshape(-1,3)[idx] if evidence_base else cur
 ok=(W.sum(1)>0)&(abs(b-evidence).max(1)<7)
 edges=[];seeds=np.zeros(N,bool);seedcount=0
 for L,R in [(key[:-1],key[1:]),(key[:,:-1],key[:,1:]),(sl,sr)]:
  good=(L>=0)&(R>=0);L=L[good];R=R[good]
  for l,r in zip(np.array_split(L,max(1,len(L)//80000)),np.array_split(R,max(1,len(R)//80000))):
   keep=ok[l]&ok[r]&((nn[l]*nn[r]).sum(1)>.78)&(np.sum((pos[l]-pos[r])**2,axis=1)<.006**2)
   l,r=l[keep],r[keep]
   if not len(l):continue
   common=(W[l]>0)&(W[r]>0);supported=common&(abs(cols[l].astype('i2')-cols[r]).max(2)<10)&smooth[l]&smooth[r]
   # If a continuing source actually contains a strong material edge, abstain.
   real=(common&(abs(cols[l].astype('i2')-cols[r]).max(2)>15)).any(1)
   okedge=supported.any(1)&~real
   dominant_shift=np.max(abs(mix[l]-mix[r]),axis=1)>.32
   diff=abs(evidence[l]-evidence[r]).max(1)
   seed=okedge&dominant_shift&(diff>16)
   seeds[l[seed]]=True;seeds[r[seed]]=True;seedcount+=int(seed.sum())
   # For propagation the paint must be consistent locally in its own views.
   keep=okedge&((diff<13)|seed)
   edges.append((l[keep],r[keep]))
 L=np.concatenate([q[0] for q in edges]);R=np.concatenate([q[1] for q in edges]);domain=seeds.copy()
 for _ in range(5):
  active=domain[L]|domain[R];domain[L[active]]=True;domain[R[active]]=True
 active=domain[L]&domain[R];L=L[active];R=R[active];count=np.bincount(np.r_[L,R],minlength=N)
 ids=np.flatnonzero(domain&(count>0));q=cur.copy()
 for _ in range(12):
  total=np.zeros((N,3),'f');np.add.at(total,L,q[R]);np.add.at(total,R,q[L])
  q[ids]=.75*(total[ids]+.13*cur[ids])/(count[ids,None]+.13)+.25*q[ids]
 result=tex.copy();result.reshape(-1,3)[idx[ids]]=q[ids]
 Image.fromarray(result.round().clip(0,255).astype('B')).save(out/'albedo.png');(out/'informe.json').write_text(json.dumps({'edge_seeds':seedcount,'domain':len(ids),'changed':int((abs(cur-q).max(1)>.51).sum())},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['job','base','out']:p.add_argument(k,type=Path)
 p.add_argument('--evidence-base',type=Path);main(**vars(p.parse_args()))
