"""Smooth an exposure-only proposal on connected pigment regions. Reject a region
when the alternate loses guide-supported edges or has incompatible material. No new MR."""
from pathlib import Path
import numpy as np,json,argparse
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from PIL import Image
from material_vote import rgb,sample,keys,weights
from confirmed_component import seam_pairs
from swap_evidence import family
from groove_audit import grads
def palette(a):
 # Modes of the actual pigment distribution, not hue bins with a fixed origin.
 # Shade normalization prevents arbitrarily splitting a broad surface through its centre.
 rgb=(a+10)/(a.sum(1,keepdims=True)+30);uv=rgb[:,[0,2]]
 hist,_,_=np.histogram2d(*uv[::4].T,bins=96,range=[[0,1],[0,1]])
 den=nd.gaussian_filter(hist,1.8);maxima=(den>=nd.maximum_filter(den,9))&(den>max(1,den.max()*.002))
 peaks=(np.argwhere(maxima)+.5)/96
 if not len(peaks):return np.zeros(len(a),int)
 return cKDTree(peaks).query(uv,workers=3)[1]
def same_finish(left,right):
 # glTF uses G for roughness, B for metallic; R is not a finish classifier.
 return (abs(left[...,1].astype('f')-right[...,1])<=22)&(abs(left[...,2].astype('f')-right[...,2])<=16)
def apply(job,cams,base,alternate,proposal,out,learned=False,palette_veto=False,finish=None):
 out.mkdir(exist_ok=False);tex=rgb(base);T=len(tex);idx=np.fromfile(job/'index.bin','i4');N=len(idx);pos=np.fromfile(job/'pos.bin','f').reshape(-1,3);nn=np.fromfile(job/'nrm.bin','f').reshape(-1,3)
 material=rgb(finish).reshape(-1,3)[idx] if finish else None
 a=tex.reshape(-1,3)[idx];btex=rgb(alternate);b=btex.reshape(-1,3)[idx];p=rgb(proposal).reshape(-1,3)[idx]
 log=np.log((p.mean(1)+6)/(a.mean(1)+6));cl=palette(a) if learned else family(a);key=np.full((T,T),-1,'i4');key.flat[idx]=np.arange(N)
 sl,sr=seam_pairs(job/'mesh.tmesh',T,key);L=[];R=[]
 for l,r in [(key[:-1],key[1:]),(key[:,:-1],key[:,1:]),(sl,sr)]:
  ok=(l>=0)&(r>=0);l=l[ok];r=r[ok];ok=(cl[l]==cl[r])&((nn[l]*nn[r]).sum(1)>.38)&(abs(a[l]-a[r]).max(1)<50)&(((pos[l]-pos[r])**2).sum(1)<.012**2)
  if material is not None:ok&=same_finish(material[l],material[r])
  L.append(l[ok]);R.append(r[ok])
 l=np.concatenate(L);r=np.concatenate(R);_,cc=connected_components(coo_matrix((np.ones(len(l),'B'),(l,r)),shape=(N,N)).tocsr(),directed=False)
 cnt=np.bincount(cc);big=np.flatnonzero(cnt>800);hist=[np.zeros(len(cnt)) for _ in range(2)]
 for i,k in enumerate(keys):
  if not (cams/f'{k}-ref.png').exists():continue
  uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);z=uv[...,2];vis=uv[...,3]>0
  guide=rgb(cams/f'{k}-ref.png');old,new=[sample(t,uv[...,1]*2047,uv[...,0]*2047) for t in (tex,btex)]
  valid=nd.distance_transform_edt(vis&(np.asarray(Image.open(cams/f'{k}-mask.png').convert('L'))>245)&((nd.maximum_filter(z,3)-nd.minimum_filter(z,3))<.035))>3
  rg,rm=grads(guide);og,om=grads(old);ng,nm=grads(new)
  dist,ix=nd.distance_transform_edt(~(valid&(rm>.028)),return_indices=True);g=rg[ix[0],ix[1]]
  yes=valid&(om>.026)&(dist<3.6)&((og*g).sum(2)>.78*om*np.linalg.norm(g,axis=2))
  lost=yes&((ng*og).sum(2)<.48*om**2)
  y,x,w=np.memmap(job/f'obs{i}.bin','f',mode='r').reshape(-1,3).T;ys=y.round().astype(int).clip(0,511);xs=x.round().astype(int).clip(0,511)
  for h,flag in zip(hist,(yes,lost)):h+=np.bincount(cc,weights=(w/weights[i])*flag[ys,xs],minlength=len(cnt))
 # A healed pigment may span seams or disconnected pieces. Pool feature-loss
 # evidence for *veto only*, never propagate colour donors to another surface.
 feat=np.zeros((len(cnt),),int);feat[cc]=cl
 pmass=np.bincount(feat,weights=hist[0]);plost=np.bincount(feat,weights=hist[1]);pratio=plost/np.maximum(pmass,1)
 exp=np.zeros(N,'f');rep=[]
 for tag in big:
  rows=np.flatnonzero(cc==tag);n=len(rows);ex=float(hist[0][tag]);frac=float(hist[1][tag]/max(ex,1));raw=log[rows];take=abs(raw)>.035
  if take.mean()<.025:continue
  veto=ex>max(20,.0015*n) and frac>.32
  if palette_veto:
   material=cl[rows[0]]
   veto=(pmass[material]>80 and pratio[material]>.32) or (ex>max(20,.0015*n) and frac>.50)
  if not veto:
   # Spatially continuous gain, including zero evidence; sparse donors are sampled
   # from this connected surface only. No imprint of the donor's fine texture.
   sub=rows[::max(1,min(11,len(rows)//1500))];F=lambda r:np.column_stack((pos[r],.042*nn[r]))
   tree=cKDTree(F(sub))
   for q in np.array_split(rows,max(1,len(rows)//15000)):
    ds,j=tree.query(F(q),k=min(64,len(sub)),workers=3);ww=np.exp(-.5*(ds/.024)**2);g=log[sub[j]]
    exp[q]=(g*ww).sum(1)/ww.sum(1).clip(1e-8)
  rep.append({'size':n,'family':int(cl[rows[0]]),'supported_edge_mass':round(ex),'lost':round(frac,3),'veto':bool(veto),'pooled_loss':round(float(pratio[cl[rows[0]]]),3)})
 # Include only surface texels with direct colour; do not infer occluded values.
 covered=np.fromfile(job/'coverage.bin','B')[idx]>0;exp[~covered]=0
 tex.reshape(-1,3)[idx]=a*np.exp(exp[:,None]);Image.fromarray(tex.clip(0,255).round().astype('B')).save(out/'albedo.png');(out/'informe.json').write_text(json.dumps(rep,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['job','cams','base','alternate','proposal','out']:p.add_argument(k,type=Path)
 p.add_argument('--finish',type=Path);p.add_argument('--learned',action='store_true');p.add_argument('--palette-veto',action='store_true');apply(**vars(p.parse_args()))
