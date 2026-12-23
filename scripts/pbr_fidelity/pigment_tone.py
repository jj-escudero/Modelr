"""Model-fitted low-frequency contrast calibration. Estimate a single monotone
value curve per well-observed pigment, with a colour- and finish-compatibility
gate, instead of a texel mask that can stamp silhouettes or lose plate outlines.
Not intended to recolour, infer new detail, or change the MR atlas."""
from pathlib import Path
import numpy as np,json,argparse
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from PIL import Image
from material_vote import rgb,sample,keys
from guided_value import lum,normalized,low
from groove_audit import grads
def modes(a):
 uv=(a+10)/(a.sum(1,keepdims=True)+30);uv=uv[:,[0,2]]
 hist,_,_=np.histogram2d(*uv[::4].T,bins=96,range=[[0,1],[0,1]])
 den=nd.gaussian_filter(hist,1.8);maxima=(den>=nd.maximum_filter(den,9))&(den>max(1,den.max()*.002))
 return (np.argwhere(maxima)+.5)/96
def classify(a,peaks):
 uv=((a+10)/(a.sum(-1,keepdims=True)+30))[...,[0,2]].reshape(-1,2)
 ds,ix=cKDTree(peaks).query(uv,k=min(2,len(peaks)),workers=2)
 if len(peaks)==1:return np.zeros(len(uv),int),np.ones(len(uv),'f')
 return ix[:,0],np.clip((ds[:,1]-ds[:,0]-.008)/.038,0,1)
def run(cams,job,base,finish,alternate,out):
 out.mkdir(exist_ok=False);tex=rgb(base);mt=rgb(finish);btex=rgb(alternate);idx=np.fromfile(job/'index.bin','i4');peaks=modes(tex.reshape(-1,3)[idx]);data=[[] for _ in peaks];edges=np.zeros((len(peaks),2))
 for k in keys:
  if not (cams/f'{k}-ref.png').exists():continue
  uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);z=uv[...,2];vis=uv[...,3]>0
  guide=rgb(cams/f'{k}-ref.png');old,new,mr=[sample(t,uv[...,1]*2047,uv[...,0]*2047) for t in (tex,btex,mt)]
  valid=nd.distance_transform_edt(vis&(np.asarray(Image.open(cams/f'{k}-mask.png').convert('L'))>245)&((nd.maximum_filter(z,3)-nd.minimum_filter(z,3))<.035))>4
  rg,rm=grads(guide);og,om=grads(old);ng,nm=grads(new)
  dist,ix=nd.distance_transform_edt(~(valid&(rm>.028)),return_indices=True);g=rg[ix[0],ix[1]]
  yes=valid&(om>.026)&(dist<3.6)&((og*g).sum(2)>.78*om*np.linalg.norm(g,axis=2))
  lost=yes&((ng*og).sum(2)<.48*om**2)
  cl,conf=classify(old,peaks);cl=cl.reshape(z.shape);conf=conf.reshape(z.shape)
  A,B,G=[low(x,1.5) for x in (old,new,guide)];l,m,n=map(lum,(A,B,G))
  # Broad flat reference neighbourhood, plausible same pigment, never the outer silhouette.
  mask=valid&(conf>.7)&(l>24)&(n>24)&(n<231)&((nd.maximum_filter(n,7)-nd.minimum_filter(n,7))<24)&(abs(normalized(A)-normalized(G)).max(2)<.155)&(abs(normalized(A)-normalized(B)).max(2)<.14)
  for tag in range(len(peaks)):
   ok=mask&(cl==tag);edges[tag]+=[(yes&(cl==tag)).sum(),(lost&(cl==tag)).sum()]
   data[tag].append(np.column_stack([l[ok],m[ok],n[ok],mr[ok,1],mr[ok,2]]))
 a=tex.reshape(-1,3);T=len(tex);cl,conf=classify(a,peaks);ml=mt.reshape(-1,3);l=a@np.array([.299,.587,.114],dtype='f')
 res=tex.copy();report=[]
 for tag,parts in enumerate(data):
  mass,lost=edges[tag];ratio=lost/max(mass,1);rec={'cluster':tag,'support':int(mass),'lost':round(float(ratio),3),'windows':[]};report.append(rec)
  if mass>80 and ratio>.45:rec['abstained']='alternate loses guide-confirmed contours';continue
  # Fit transfer with multi-camera medians in brightness bins. Require the candidate and guide
  # to move together; account for alternate under- and over-shoot rather than copying the guide.
  centers=np.arange(8,256,12);med=[];supports=[]
  for c in centers:
   vv=[];fin=[]
   for rows in parts:
    sub=rows[abs(rows[:,0]-c)<10]
    if len(sub)<22:continue
    d=sub[:,1]-sub[:,0];g=sub[:,2]-sub[:,0]
    target=np.sign(g)*np.minimum(abs(d),abs(g))*(np.sign(d)==np.sign(g))
    # A lit reference alone does not establish a change in intrinsic reflectance.
    vv.append(float(np.median(target)));fin.append(np.median(sub[:,3:],axis=0))
   if len(vv)>=3 and np.percentile(vv,75)-np.percentile(vv,25)<16:
    v=float(np.median(vv));sign=np.sum(np.sign(vv)==np.sign(v));take=sign>=max(3,.7*len(vv)) and abs(v)>6
    med.append(np.clip(v,-38,38) if take else 0);supports.append(np.median(fin,axis=0));rec['windows'].append([int(c),round(med[-1],1),len(vv)])
   else:med.append(0);supports.append([np.nan,np.nan])
  med=nd.gaussian_filter1d(np.asarray(med,dtype=float),1)
  # Bound the derivative of the transfer: existing detail cannot collapse or invert.
  for i in range(1,len(med)):med[i]=np.clip(med[i],med[i-1]-4.8,med[i-1]+4.8)
  for i in range(len(med)-2,-1,-1):med[i]=np.clip(med[i],med[i+1]-4.8,med[i+1]+4.8)
  ids=np.flatnonzero(cl==tag);L=l[ids];v=np.interp(L,centers,med);fs=np.array(supports);ok=np.isfinite(fs[:,0])
  if ok.sum()<3:continue
  f=np.stack([np.interp(L,centers[ok],ch[ok]) for ch in fs.T],axis=1);fd=abs(f-ml[ids,1:]).max(1)
  v*=conf[ids]*np.clip((55-fd)/30,0,1)
  res.reshape(-1,3)[ids]=a[ids]*(1+v/np.maximum(L,15))[:,None]
 Image.fromarray(res.clip(0,255).round().astype('B')).save(out/'albedo.png');(out/'informe.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['cams','job','base','finish','alternate','out']:p.add_argument(k,type=Path)
 run(**vars(p.parse_args()))
