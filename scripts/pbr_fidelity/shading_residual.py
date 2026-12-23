"""Experimental: estimate excess darkening relative to an aligned guide across
neighbouring points with consistent pigment, rejecting material/depth boundaries.
Unchanged coverage holes, high-frequency detail and MR. Not intrinsic-image decomposition."""
from pathlib import Path
import numpy as np,json,argparse
from scipy import ndimage as nd
from PIL import Image
from material_vote import rgb,sample,keys,weights
def luma(x):return x@np.array([.299,.587,.114],dtype='f')
def normc(x):return (x+10)/(luma(x)[:,:,None]+10)
def proposal(old,ref,z,m):
 o=nd.gaussian_filter(old,(1.2,1.2,0));r=nd.gaussian_filter(ref,(1.2,1.2,0))
 a,b=luma(o),luma(r);c,d=normc(o),normc(r)
 # Equal-hue, moderate-luma regions only: avoid deep values where ratios are unstable.
 valid=m&(a>30)&(b>35)&(b<228)&(abs(c-d).max(2)<.18)
 valid &= ((nd.maximum_filter(z,3)-nd.minimum_filter(z,3))<.035)
 def shift(v,y,x):return np.roll(v,(y,x),(0,1))
 evidence=[]
 for radius in (7,13,22):
  for y,x in [(0,radius),(0,-radius),(radius,0),(-radius,0),(radius,radius),(-radius,radius),(radius,-radius),(-radius,-radius)]:
   aa=shift(a,y,x);bb=shift(b,y,x)
   k=valid&shift(valid,y,x)&shift(valid,y//2,x//2)&(abs(z-shift(z,y,x))<.07)
   for field in [c,d]:
    k&=(abs(field-shift(field,y,x)).max(2)<.065)&(abs(field-shift(field,y//2,x//2)).max(2)<.065)
   # No strong reference edge between pair or bright highlight as anchor.
   k&=(abs(b-bb)<31)&(abs(b-shift(b,y//2,x//2))<24)&(aa>50)&(bb<228)
   excess=(aa*(b+8)/(bb+8)-a)
   evidence.append(np.where(k,excess,np.nan))
 e=np.stack(evidence);cnt=np.isfinite(e).sum(0);pos=(e>13).sum(0)
 # Require several independent offsets; no single bright rim can raise a whole area.
 sel=(pos>=4)&(pos>=.38*cnt)&valid
 lev=np.sort(np.nan_to_num(e,nan=-999),axis=0)
 quant=np.take_along_axis(lev,(24-np.maximum(1,np.ceil(cnt*.27)).astype(int))[None],axis=0)[0]
 corr=np.clip((quant-7)*.67,0,26)*sel
 return nd.median_filter(corr,3)*valid
def main(job,cams,base,out):
 out.mkdir(exist_ok=False);tex=rgb(base);idx=np.fromfile(job/'index.bin','i4');N=len(idx);src=tex.reshape(-1,3)[idx]
 total=np.zeros(N,'f');ws=np.zeros(N,'f');veto=np.zeros(N,'f');peak=np.zeros(N,'f');report={}
 for i,k in enumerate(keys):
  if not (cams/f'{k}-ref.png').exists():continue
  uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);z=uv[:,:,2];vis=uv[:,:,3]>0
  guide=rgb(cams/f'{k}-ref.png');old=sample(tex,uv[:,:,1]*2047,uv[:,:,0]*2047)
  ok=nd.binary_erosion(vis&(np.asarray(Image.open(cams/f'{k}-mask.png').convert('L'))>245),iterations=4)
  corr=proposal(old,guide,z,ok);report[k]=int((corr>4).sum())
  y,x,w=np.memmap(job/f'obs{i}.bin','f',mode='r').reshape(-1,3).T;ys=y.round().astype(int).clip(0,511);xs=x.round().astype(int).clip(0,511)
  weight=w/weights[i]*ok[ys,xs]*(abs(old[ys,xs]-src).max(1)<16);sc=corr[ys,xs]
  total+=sc*weight;ws+=weight;peak=np.maximum(peak,weight*(sc>4))
  duplicate=(abs(guide-old).max(2)<15)
  veto=np.maximum(veto,weight*duplicate[ys,xs])
 gain=total/ws.clip(.001);gain[(peak<.13)|(veto>.5*peak)]=0
 lum=src@np.array([.299,.587,.114],dtype='f');new=src*(1+gain/np.maximum(lum,12))[:,None];tex.reshape(-1,3)[idx]=new
 Image.fromarray(tex.clip(0,255).round().astype('B')).save(out/'albedo.png');report['atlas_change_gt4']=int((gain>4).sum());(out/'informe.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['job','cams','base','out']:p.add_argument(k,type=Path)
 main(**vars(p.parse_args()))
