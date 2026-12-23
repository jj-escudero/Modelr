"""Experimental: symmetric, geodesically bounded correction of abrupt view switches.
A smooth camera must continue across the actual surface. Predict the amount of the
bake discontinuity from its two radiometric observations; do not blur atlas RGB."""
from pathlib import Path
import numpy as np,json,argparse
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from PIL import Image
from material_vote import rgb,sample
from confirmed_component import seam_pairs
def lum(a):return a@np.array([.299,.587,.114],dtype='f')
def match_hue(a,b):
 return (abs((a+9)/(lum(a)[...,None]+9)-(b+9)/(lum(b)[...,None]+9)).max(-1)<.25)&(lum(a)>20)&(lum(b)>20)
def main(job,base,out,radius=.022):
 if not 0<radius<=.05:raise ValueError('unsupported normalized surface radius')
 out.mkdir(exist_ok=False);idx=np.fromfile(job/'index.bin','i4');N=len(idx);tex=rgb(base);cur=tex.reshape(-1,3)[idx]
 b=rgb(job/'bake0.png').reshape(-1,3)[idx];pos=np.fromfile(job/'pos.bin','f').reshape(-1,3);nn=np.fromfile(job/'nrm.bin','f').reshape(-1,3)
 T=len(tex);assert T==2048;key=np.full((T,T),-1,'i4');key.flat[idx]=np.arange(N)
 sl,sr=seam_pairs(job/'mesh.tmesh',T,key);L=[];R=[]
 for l,r in [(key[:-1],key[1:]),(key[:,:-1],key[:,1:]),(sl,sr)]:
  ok=(l>=0)&(r>=0);l=l[ok];r=r[ok];ok=(((pos[l]-pos[r])**2).sum(1)<.008**2)&((nn[l]*nn[r]).sum(1)>.72)
  L.append(l[ok]);R.append(r[ok])
 l=np.concatenate(L);r=np.concatenate(R)
 V=np.zeros((N,6,3),'B');W=np.zeros((N,6),'f');smooth=np.zeros((N,6),bool);dec=rgb(job/'decoder-color.png')
 for i in range(6):
  y,x,w=np.memmap(job/f'obs{i}.bin','f',mode='r').reshape(-1,3).T;ok=w>0;W[:,i]=w
  im=dec[:,512*i:512*(i+1)];V[ok,i]=sample(im,y[ok],x[ok]).round().clip(0,255)
  inten=lum(im);ran=nd.maximum_filter(inten,5)-nd.minimum_filter(inten,5)
  smooth[ok,i]=ran[y[ok].round().astype(int).clip(0,511),x[ok].round().astype(int).clip(0,511)]<24
 W/=W.sum(1,keepdims=True).clip(1e-10);count=(W>0).sum(1)
 # Search only edges where the original baked colour actually jumps.
 cut=abs(b[l]-b[r]).max(1)>17;left=l[cut];right=r[cut]
 best=np.zeros(N,'f');dst=cur.copy();reports=[]
 for i in range(6):
  for j in range(6):
   if i==j:continue
   hi=np.where(W[left,i]>W[right,i],left,right);lo=np.where(hi==left,right,left)
   dw=W[hi,i]-W[lo,i];cand=(dw>.32)&(W[lo,i]<.015)&(W[hi,j]>.04)&(W[lo,j]>.93)&(count[hi]==2)&(count[lo]<=2)&smooth[hi,i]&smooth[hi,j]&smooth[lo,j]
   hi,lo,dw=hi[cand],lo[cand],dw[cand]
   if not len(hi):continue
   v=V[hi,i].astype('f');u=V[hi,j].astype('f');u2=V[lo,j].astype('f')
   # This step must be explained by changing contributor weights, not a real RGB boundary.
   di=v-u;fit=abs((b[hi]-b[lo])-dw[:,None]*di).max(1)
   ok=(fit<11)&(abs(u-u2).max(1)<13)&match_hue(v,u)&(abs(di).max(1)>26)&(abs(b[lo]-u2).max(1)<8)
   hi,lo,di=hi[ok],lo[ok],di[ok]
   if not len(hi):continue
   seeds=np.r_[hi,lo];mid=np.tile((W[hi,i]+W[lo,i])*.5,2);delta=np.tile(di,(2,1));cont=np.tile(V[hi,j],(2,1))
   seed,inv=np.unique(seeds,return_index=True);mid=mid[inv];delta=delta[inv];cont=cont[inv].astype('f')
   # Euclidean prefilter only; graph path and same continuing donor are mandatory.
   rows=np.flatnonzero((W[:,j]>.035)&(W[:,i]+W[:,j]>.995)&smooth[:,j]);dd=cKDTree(pos[seed]).query(pos[rows],workers=3)[0];rows=rows[dd<=radius+.002]
   lookup=np.full(N,-1,'i4');lookup[rows]=np.arange(len(rows));el=lookup[l];er=lookup[r];ok=(el>=0)&(er>=0);gl=l[ok];gr=r[ok];el=el[ok];er=er[ok]
   ok=abs(V[gl,j].astype('i2')-V[gr,j]).max(1)<13
   both=(W[gl,i]>0)&(W[gr,i]>0)
   ok&=~(both&(abs(V[gl,i].astype('i2')-V[gr,i]).max(1)>16))
   el,er,gl,gr=el[ok],er[ok],gl[ok],gr[ok]
   dist=np.maximum(np.linalg.norm(pos[gl]-pos[gr],axis=1),.00010)
   graph=coo_matrix((dist,(el,er)),shape=(len(rows),len(rows))).tocsr()
   sid=lookup[seed];present=sid>=0
   if not present.any():continue
   D,_,source=dijkstra(graph,directed=False,indices=sid[present],min_only=True,return_predecessors=True,limit=radius)
   reachable=np.isfinite(D);ids=rows[reachable];seedno=np.searchsorted(seed,rows[source[reachable]]);sc=(1-(D[reachable]/radius)**2).clip(0,1)**2
   dd=delta[seedno];cj=V[ids,j].astype('f');same=abs(cj-cont[seedno]).max(1)<18
   mono=(nn[ids]*nn[seed[seedno]]).sum(1)>.72
   # Only adjust an existing prior fix if it lies on this same donor transition.
   prev=cur[ids]-b[ids];a=(prev*dd).sum(1)/np.maximum((dd*dd).sum(1),1)
   compatible=(abs(prev-a[:,None]*dd).max(1)<5)&(abs(a)<.8)
   # Check explanatory colour even beyond the dual-view region.
   model=cj+W[ids,i,None]*dd;matches=abs(model-b[ids]).max(1)<13
   sc*=same&mono&compatible&matches
   select=sc>best[ids];score=sc[select];q=ids[select];cor=(mid[seedno[select]]-W[q,i])[:,None]*dd[select]
   dst[q]=cur[q]+score[:,None]*(b[q]+cor-cur[q]);best[q]=score
   reports.append({'views':[i,j],'verified_edges':len(hi),'alterable':len(q)})
 tex.reshape(-1,3)[idx]=dst;Image.fromarray(tex.clip(0,255).round().astype('B')).save(out/'albedo.png')
 (out/'informe.json').write_text(json.dumps({'pairs':reports,'changed_gt1':int((abs(dst-cur).max(1)>1).sum())},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['job','base','out']:p.add_argument(k,type=Path)
 p.add_argument('--radius',type=float,default=.022);main(**vars(p.parse_args()))
