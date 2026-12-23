from pathlib import Path
import numpy as np,json,os
from PIL import Image
from scipy.ndimage import map_coordinates
m,h=map(Path,[os.environ['M25'],os.environ['M18']]);lines=[l.split('\t') for l in (m/'lista.tsv').read_text().splitlines()];ch=lambda x:(x+3)/(x+3).sum(-1,keepdims=True)
def source_map(d,k,im):
 alpha=im[:,:,3]>229;y,x=np.where(alpha);x0,x1,y0,y1=x.min(),x.max(),y.min(),y.max()
 # Replicate native ImageX.alignedReference (with rowwise restricted silhouette), not an optimized alignment to a texture.
 xmin,xmax,ymin,ymax=np.float32(json.loads((d/(k+'-limites.json')).read_text()));e=np.arange(512,dtype='f');sx=(x1-x0)/(xmax-xmin);gx=(e-xmin)*sx+x0;gy=(e-ymin)*(y1-y0)/(ymax-ymin)+y0
 sil=np.fromfile(d/(k+'-silueta.u8'),'B').reshape(256,256);lo=np.zeros(512);hi=np.zeros(512)
 for i in range(512):
  row=int(np.floor(gy[i]+.5));sy=int(np.floor(i*255/511+.5));s=np.flatnonzero(sil[sy]==1)
  if row<0 or row>=len(alpha) or len(s)<2 or s[-1]-s[0]<=4:continue
  span=np.flatnonzero(alpha[row]);left,right=s[[0,-1]]*511/255
  if not len(span):continue
  a,b=span[[0,-1]]-((np.array([left,right])-xmin)*sx+x0);lim=min((x1-x0)*.04,(right-left)*sx*.2)
  if max(abs(a),abs(b))>=lim:continue
  hi[i]=(b-a)/(right-left);lo[i]=a-left*hi[i]
 def smooth(v):
  p=np.r_[0,np.cumsum(v)];i=np.arange(512);l=(i-4).clip(0,512);r=(i+5).clip(0,512);return ((p[r]-p[l])/(r-l))[:,None]
 gx=gx[None,:]+np.clip(smooth(lo)+smooth(hi)*e[None,:],-(x1-x0)*.04,(x1-x0)*.04)
 return np.stack([np.broadcast_to(gy[:,None],gx.shape),gx],axis=2)
def sample(img,xy):return np.stack([map_coordinates(c,xy.reshape(-1,2).T,order=1,mode='nearest',prefilter=False) for c in img.astype('f').transpose(2,0,1)],1)
def run(k):
 d=m/k;en=np.load(m/(k+'-inscripcion-qa.npz'));md=json.loads((h/k/'procedencia.json').read_text());reg=Path(md['reg']);doc={};re={};pred={};native={}
 for name,v,f,_,_ in lines:
  if name!=k:continue
  im=np.array(Image.open(f).convert('RGBA'));mp=source_map(d,v,im);xy=(mp+.5)*np.array([512/im.shape[0],512/im.shape[1]])-.5;xy.astype('<f4').tofile(d/(v+'-coords-qa.f32'));pred[v]=ch(sample(im[:,:,:3],mp));native[v]=ch(sample(np.asarray(Image.open(d/(v+'-sensor.png')).convert('RGB')),xy));r=np.asarray(Image.open(reg/(v+'-ref.png')).convert('RGB')).astype('f');re[v]=ch(r.reshape(-1,3));ids=[]
  for key in en.files:
   a,b,_=key.split('_')
   if v==a:ids.extend(en[key][:,:2].ravel())
   elif v==b:ids.extend(en[key][:,2:].ravel())
  ids=np.unique(ids);err=abs(sample(im[:,:,:3],mp.reshape(-1,2)[ids])-r.reshape(-1,3)[ids]).mean(1);doc[v]={'endpoints':len(ids),'rgb_registration_p50_95_99':np.percentile(err,[50,95,99]).round(3).tolist() if len(ids) else []}
 met={}
 for cls in ('perdidas','conservadas','ausencia'):
  res=np.zeros(3,'i')
  for key in en.files:
   a,b,c=key.split('_')
   if c!=cls:continue
   f,t,s,z=en[key].T;votes=[]
   for n,i,j in [(a,f,t),(b,s,z)]:
    gt=re[n][j]-re[n][i];amp=np.linalg.norm(gt,axis=1);ds=[p[n][j]-p[n][i] for p in (pred,native)];votes.append(np.stack([np.linalg.norm(v,axis=1)>.045 if c=='ausencia' else (gt*v).sum(1)>.5*amp**2 for v in ds]))
   res+=np.r_[len(f),((votes[0]|votes[1]) if c=='ausencia' else (votes[0]&votes[1])).sum(1)]
  met[cls]=res.tolist()
 (d/'registro-qa.json').write_text(json.dumps({'vistas':doc,'tests_n_original_nativo':met},indent=2));print(k,met,doc)
if __name__=='__main__':
 import sys
 for k in sys.argv[1:] or ('orco','robot','traje'):run(k)
