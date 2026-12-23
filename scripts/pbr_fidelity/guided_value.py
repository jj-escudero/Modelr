"""Experimental, same-mesh A/B only. Transfer bounded low-frequency value, never
the alternate material's RGB, spatial detail or finish, where both an aligned
flat guide neighbourhood and an independent Paint proposal support the change."""
from pathlib import Path
import numpy as np,json,argparse
from scipy import ndimage as nd
from PIL import Image
from material_vote import rgb,sample,keys,weights
def lum(a):return a@np.array([.299,.587,.114],dtype='f')
def low(a,s):return nd.gaussian_filter(a,(s,s,0))
def normalized(x):return (x+12)/(lum(x)[...,None]+12)
def perview(a,b,g,valid):
 A,B,G=[low(x,2) for x in (a,b,g)];l,m,n=map(lum,(A,B,G))
 # A locally steady multiplicative factor preserves drawing and existing microdetail.
 log=np.log((m+6)/(l+6));corr=nd.gaussian_filter(log,4);dev=nd.gaussian_filter(abs(log-corr),4)
 # Require stable pigment in all three images. Never inherit coloured paint or gloss.
 Z=np.maximum(abs(normalized(A)-normalized(G)).max(2),abs(normalized(B)-normalized(A)).max(2))
 # Lower bound for improvement, tested against every plausible guide brightness in a 7px window.
 lo=nd.minimum_filter(n,7);hi=nd.maximum_filter(n,7)
 gain=np.minimum(abs(l-lo)-abs(m-lo),abs(l-hi)-abs(m-hi))
 v=valid&(l>30)&(m>27)&(n>25)&(n<231)
 s=v*np.clip((gain-4)/13,0,1)*np.clip((.14-Z)/.055,0,1)*np.clip((.08-dev)/.04,0,1)
 # Bound extrapolation and do not purchase a match via a very large exposure shift.
 step=np.clip(corr,-.31,.31)
 veto=v&(np.maximum(abs(l-lo),abs(l-hi))<9)&(abs(l-m)>12)
 return s.astype('f'),step.astype('f'),veto
def apply(job,cams,base,alternate,out):
 out.mkdir(exist_ok=False);a=rgb(base);b=rgb(alternate);assert a.shape==b.shape==(2048,2048,3)
 idx=np.fromfile(job/'index.bin','i4');N=len(idx);src=a.reshape(-1,3)[idx]
 total=np.zeros(N,'f');ws=np.zeros(N,'f');veto=np.zeros(N,'f');peak=np.zeros(N,'f');sgn=np.zeros((N,2),'f');rep={}
 for i,k in enumerate(keys):
  if not (cams/f'{k}-ref.png').exists():continue
  uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);z=uv[...,2];vis=uv[...,3]>0
  guide=rgb(cams/f'{k}-ref.png');old,new=[sample(t,uv[...,1]*2047,uv[...,0]*2047) for t in (a,b)]
  valid=nd.distance_transform_edt(vis&(np.asarray(Image.open(cams/f'{k}-mask.png').convert('L'))>245)&((nd.maximum_filter(z,3)-nd.minimum_filter(z,3))<.035))>3
  score,step,no=perview(old,new,guide,valid);y,x,w=np.memmap(job/f'obs{i}.bin','f',mode='r').reshape(-1,3).T
  yy=y.round().astype(int).clip(0,511);xx=x.round().astype(int).clip(0,511);f=w/weights[i];same=abs(old[yy,xx]-src).max(1)<16
  st=step[yy,xx];ww=f*same*score[yy,xx];total+=st*ww;ws+=ww;peak=np.maximum(peak,ww);veto=np.maximum(veto,f*no[yy,xx])
  for j,cond in enumerate([st>0,st<0]):sgn[:,j]=np.maximum(sgn[:,j],ww*cond)
  rep[k]=int((score>.35).sum())
 conf=np.clip((peak-.12)/.37,0,1)*np.clip((peak-veto*1.6)/.22,0,1)*np.clip(1-np.min(sgn,axis=1)*4,0,1)
 val=(total/ws.clip(.001))*conf;a.reshape(-1,3)[idx]=src*np.exp(val)[:,None]
 Image.fromarray(a.round().clip(0,255).astype('B')).save(out/'albedo.png');rep['edited_gt4']=int((abs(src-a.reshape(-1,3)[idx]).max(1)>4).sum());(out/'informe.json').write_text(json.dumps(rep,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['job','cams','base','alternate','out']:p.add_argument(k,type=Path)
 apply(**vars(p.parse_args()))
