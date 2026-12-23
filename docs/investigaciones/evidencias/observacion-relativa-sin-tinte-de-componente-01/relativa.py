from pathlib import Path
import numpy as np,os,json
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
m,h,p=map(Path,[os.environ['M24'],os.environ['M18'],os.environ['M23']]);lum=np.array([.2126,.7152,.0722]);lin=lambda s:np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
def near_rel(im,obs,k,v):
 d=m/k;md=json.loads((h/k/'procedencia.json').read_text());cap=Path(md['cap']);pos=np.fromfile(cap/(v+'-p.f32'),'<f4').reshape(-1,3);nn=np.fromfile(cap/(v+'-n.f32'),'<f4').reshape(-1,3)*2-1;nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-8)
 bits=np.fromfile(d/(v+'-testigos.u8'),'B');weight=obs[:,:,4].ravel();ids=np.flatnonzero(weight>0);index=np.full(len(weight),-1);index[ids]=np.arange(len(ids));I=np.arange(len(weight)).reshape(512,512)
 q=obs[:,:,:3].reshape(-1,3);rad=obs[:,:,3].ravel();L=lin(im/255).reshape(-1,3).astype('d');C=L/np.maximum(L.sum(1,keepdims=True),1e-12);diag=np.ones(len(ids));rhs=np.zeros((len(ids),3));ri=[];ci=[];val=[]
 for st in (1,4,8):
  for X in (I,I.T):
   a,b=X[:-st].ravel(),X[st:].ravel();ok=((index[a]>=0)|(index[b]>=0))&((nn[a]*nn[b]).sum(1)>.94)&(np.linalg.norm(pos[a]-pos[b],axis=1)<.01*st)
   a,b=a[ok],b[ok];both=(index[a]>=0)&(index[b]>=0);common=both&((bits[a]&bits[b])>0)
   if st==1:
    for old in (a,b):
     ab=index[old[~both]];np.add.at(diag,ab[ab>=0],1)
   a,b=a[common],b[common];s,t=index[a],index[b];w=np.minimum(weight[a],weight[b]);wanted=q[b]-q[a]-(C[b]-C[a]);length=np.linalg.norm(wanted,axis=1);wanted*=np.maximum(0,1-(rad[a]+rad[b])/np.maximum(length,1e-9))[:,None]
   for ia,ib,sign in [(s,t,-1),(t,s,1)]:
    ri.append(ia);ci.append(ib);val.append(-w);np.add.at(diag,ia,w);np.add.at(rhs,ia,sign*w[:,None]*wanted)
 ri.append(np.arange(len(ids)));ci.append(ri[-1]);val.append(diag);A=coo_matrix((np.concatenate(val),(np.concatenate(ri),np.concatenate(ci))),shape=(len(ids),len(ids))).tocsc();dc=spsolve(A,rhs)
 cc=np.maximum(C[ids]+dc,0);Y=L[ids]@lum;target=cc*(Y/np.maximum(cc@lum,1e-10))[:,None];diff=target-L[ids];step=np.minimum(1,np.min(np.where(diff>1e-8,(1-L[ids])/np.maximum(diff,1e-8),np.where(diff< -1e-8,-L[ids]/np.minimum(diff,-1e-8),1)),axis=1));new=L[ids]+step[:,None]*diff;assert np.max(abs(new@lum-Y))<2e-6
 out=im.copy().reshape(-1,3);out[ids]=255*np.where(new<=.0031308,12.92*new,1.055*np.maximum(new,0)**(1/2.4)-.055);return out.reshape(512,512,3)
