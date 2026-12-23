from PIL import Image
import numpy as np
from scipy import ndimage as nd
from .measure import actual_taps,classify,srgb
def footprint_bounds(own,weight,nfaces):
 # Exact support of sum(weight[t] * (owner[t] == face)). Bilinear tap
 # weights are nonnegative; even arbitrarily small positive taps must count.
 h,w,nt=own.shape
 if own.shape!=weight.shape or not np.isfinite(weight).all() or (weight<0).any():raise ValueError('invalid bilinear receiver')
 y0=np.full(nfaces,h,'i');x0=np.full(nfaces,w,'i');y1=np.full(nfaces,-1,'i');x1=np.full(nfaces,-1,'i')
 for t in range(nt):
  rows,cols=np.nonzero((own[...,t]>=0)&(weight[...,t]>0));ids=own[rows,cols,t]
  np.minimum.at(y0,ids,rows);np.maximum.at(y1,ids,rows)
  np.minimum.at(x0,ids,cols);np.maximum.at(x1,ids,cols)
 return np.stack((y0,y1,x0,x1),axis=1)

def rank(a,offer,fullatlas,face,views,refs,layers_for,scene,*,collect=None):
 from pathlib import Path
 def rgb(path):return np.array(Image.open(path).convert("RGB"),dtype="f")
 options=np.unique(face[(a!=offer).any(2)]);F=(.25,.5,1.);scores=np.zeros((len(options),3,2,4),int)
 nfaces=int(face.max())+1
 assert not options.size or options.min()>=0
 lin=lambda t:np.where(t<=.04045,t/12.92,((t+.055)/1.055)**2.4)
 al=lin(a/255.);df=(lin(fullatlas/255.)-al).reshape(-1,3)
 dfs=[(lin(np.rint(a+f*(offer-a))/255.)-al).reshape(-1,3) for f in F]
 for z,n in enumerate((512,768)):
  cam=refs(n);layers=layers_for(n)
  for key in views:
   uv=np.memmap(cam/(key+'.f32'),'f','r').reshape(n,n,4);ref=rgb(cam/(key+'-ref.png'));fg=np.asarray(Image.open(cam/(key+'-mask.png')).convert('L'))>232
   ii,w=actual_taps(uv[...,:2].reshape(-1,2),face.shape);own=face.ravel()[ii].reshape(n,n,4);w=w.reshape(n,n,4);w[uv[...,3]<=0]=0
   boxes=footprint_bounds(own,w,nfaces)
   ij=ii.reshape(n,n,4);den=(df[ij]*w[...,None]).sum(2)
   win=7 if n==512 else 11
   for parent,trial,nom in layers:
    pp,ff=[scene(dd,key) for dd in (parent,trial)];assert np.array_equal(pp[...,3],ff[...,3])
    m=nd.distance_transform_edt((uv[...,3]>0)&(pp[...,3]>.99)&fg)>5*n/512
    for i,h in enumerate(options):
     y0,y1,x0,x1=boxes[h]
     if y1<0:continue
     sl=(slice(max(y0-win,0),min(y1+win+1,n)),slice(max(x0-win,0),min(x1+win+1,n)))
     coef=((own[sl]==h)*w[sl]).sum(2);mm=m[sl]&nd.maximum_filter(coef>0,win);rr=ref[sl];p0=pp[sl][...,:3]
     hp=lambda im:im-nd.uniform_filter(im,(win,win,1),mode='nearest');g=hp(rr);P=srgb(p0);ep=abs(P-rr).mean(2);dw=abs(hp(P)-g).mean(2)
     for t,f in enumerate(F):
      num=(dfs[t][ij[sl]]*((own[sl]==h)*w[sl])[...,None]).sum(2);rat=np.divide(num,den[sl],out=np.zeros_like(num),where=abs(den[sl])>1.e-7);Q=srgb(p0+rat*(ff[sl][...,:3]-p0));eq=abs(Q-rr).mean(2);tr=classify(ep,eq,20,2,mm)
      scores[i,t,z]+=np.array([tr['wrong_to_right'].sum()*nom,tr['right_to_wrong'].sum()*nom,(mm&(eq>ep+3)).sum()*nom,(mm&(abs(hp(Q)-g).mean(2)>dw+3)).sum()])
 good=(scores[:,:,:,0]>0).all(2)&(scores[:,:,:,1:]==0).all((2,3))
 if collect is not None:
  for i,t in zip(*np.where(good)):
   collect.append(dict(face=int(options[i]),fraction=F[t],predicted=scores[i,t].tolist()))
 rep={'tested':int(good.size),'eligible':int(good.sum())}
 if good.any():
  i,t=np.unravel_index(np.where(good,scores[:,:,:,0].min(2),0).argmax(),good.shape);h=options[i];rep.update(face=int(h),fraction=F[t],predicted=scores[i,t].tolist());b=a.copy();mask=face==h;b[mask]=np.rint(a[mask]+F[t]*(offer[mask]-a[mask]))
  return rep,b.astype('B')
 return rep,None
def assembly(a,offer,face,rows):
 # Keep the best minimum *per-face* gain, favor the smaller change on an exact tie.
 best={}
 for row in rows:
  h=row['face'];s=(min(x[0] for x in row['predicted']),-row['fraction'])
  if h not in best or s>best[h][0]:best[h]=(s,row['fraction'])
 factors=np.zeros(int(face.max())+1,'f4')
 for h,(_,f) in best.items():factors[h]=f
 F=np.where(face>=0,factors[np.maximum(0,face)],0)
 return np.rint(a.astype('f4')+(offer.astype('f4')-a)*F[:,:,None]).clip(0,255).astype('B')

def attribution(own,gain,loss,detail,window):
 # own[y,x,tap] counts only texels actually changed in the tested compound.
 blame=loss|nd.maximum_filter(detail,size=window)
 veto=set(map(int,np.unique(own[blame])))-{-1}
 winners=own[gain];support=set()
 if len(winners):
  h=winners.max(1);support.update(map(int,h[(h>=0)&((winners==-1)|(winners==h[:,None])).all(1)]))
 return support,veto
