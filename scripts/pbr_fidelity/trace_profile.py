"""Track a seeded pigment ridge on a homogeneous substrate in two corresponding
opposed guides. Returns guide-space paths only; no RGB projection or mesh edits."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from material_vote import sample

def tracks(guide,seeds,valid):
 labels,n=nd.label(seeds,structure=np.ones((3,3)));out=[]
 for i,sl in enumerate(nd.find_objects(labels),1):
  pts=np.column_stack(np.where(labels[sl]==i))+[sl[0].start,sl[1].start]
  if len(pts)<12:continue
  ev,V=np.linalg.eigh(np.cov(pts.T));tan=V[:,1];norm=V[:,0];ctr=np.median(pts,0)
  if ev[-1]<5*max(ev[0],.1):continue
  rad=np.clip(np.sqrt(ev[0])*3+8,10,16);offs=np.linspace(-rad,rad,33)
  def cross(p,norm):
   xy=p+offs[:,None]*norm
   if ((xy<0)|(xy>np.array(valid.shape)-1)).any() or not valid[tuple(xy.round().astype(int).T)].all():return None
   return sample(guide,*xy.T)
  pr=cross(ctr,norm)
  if pr is None:continue
  host=(pr[:3].mean(0)+pr[-3:].mean(0))/2;axis=np.median(guide[tuple(pts.T)],0)-host;axis-=axis.mean();signal=np.linalg.norm(axis)
  if signal<15:continue
  axis/=signal
  # A "missing pigment" seed can lie on one shoulder rather than the ridge.
  # Centre it before both walks so joining them does not add a transverse kink.
  val=(pr-host)@axis;lab,_=nd.label(val>max(8,.20*signal));hits=np.flatnonzero(lab)
  if not len(hits):continue
  hit=hits[np.argmin(abs(offs[hits]))];seg=lab==lab[hit]
  ctr=ctr+norm*np.average(offs[seg],weights=val[seg])
  def walk(direction):
   loc=ctr.copy();vec=direction.copy();path=[]
   for _ in range(max(valid.shape)//2):
    nv=np.array([-vec[1],vec[0]]);p=loc+vec*2;c=cross(p,nv)
    if c is None:break
    fl=np.stack([c[:3].mean(0),c[-3:].mean(0)])
    if abs(fl-host).max()>38 or np.ptp(fl,axis=0).max()>33:break
    val=(c-fl.mean(0))@axis
    # Follow the same peak: a disconnected second stripe on this cross-section cannot drag the path.
    lab,m=nd.label(val>max(8,.20*signal));hits=np.flatnonzero(lab>0)
    if not len(hits):break
    near=hits[np.argmin(abs(offs[hits]))];seg=lab==lab[near];amp=val[seg].max()
    if amp<max(14,.40*signal) or abs(offs[near])>rad*.32:break
    center=np.average(offs[seg],weights=val[seg]);width=np.ptp(offs[seg])
    if width>1.55*rad or abs(center)>rad*.55:break
    new=p+nv*center;step=new-loc;vec=.85*vec+.15*step/np.linalg.norm(step);vec/=np.linalg.norm(vec)
    if vec@direction<.50:break
    path.append(new);loc=new
   return path
  path=np.array(walk(-tan)[::-1]+[ctr]+walk(tan))
  if len(path)>=12:out.append(dict(path=path,axis=axis,host=host,radius=rad))
 # Independent seed fragments may recover the same continuous trace. Keep the longest.
 unique=[]
 for t in sorted(out,key=lambda a:-len(a['path'])):
  if any(t['axis']@q['axis']>.9 and (cKDTree(q['path']).query(t['path'])[0]<3).mean()>.8 for q in unique):continue
  unique.append(t)
 return unique

def paired(a,b,width):
 accepted=[]
 for i,t in enumerate(a):
  for j,u in enumerate(b):
   if t['axis']@u['axis']<.90 or abs(t['host']-u['host']).max()>28:continue
   p=t['path'];q=u['path'].copy();q[:,1]=width-1-q[:,1]
   ds=cKDTree(q).query(p)[0];dt=cKDTree(p).query(q)[0]
   if min((ds<4).mean(),(dt<4).mean())>=.70:accepted.append((i,j))
 return accepted
