from pathlib import Path
import numpy as np,os,json
from PIL import Image,ImageDraw
q=Path(os.environ['M17']);keys=['front','left','back','right','top','bottom']
base=q.parent/'traje-seis-desde-shape-factorial-01';cam=base/'camaras-de-soporte';d=q/'traje'
def orange(a):
 r,g,b=a.transpose(2,0,1).astype(float);return (r-g>27)&(g-b>8)&(r>1.5*np.maximum(b,1))
def lens(mask,g,z):
 # indexed by normalized silhouette height; in top view the central helmet is the central 24% of arm span
 y,x=np.where(g);xmin,xmax=x.min(),x.max();ymin,ymax=y.min(),y.max()
 r=[]
 for u in z:
  yy=round(ymin+(ymax-ymin)*u);xx=np.where(g[yy])[0]
  if not len(xx):r.append(None);continue
  start,stop=max(xx[0],int(xmin+.38*(xmax-xmin))),min(xx[-1],int(xmin+.62*(xmax-xmin)))
  xs=np.flatnonzero(mask[yy,start:stop])+start
  if len(xs)==0:r.append(None);continue
  clusters=np.split(xs,np.where(np.diff(xs)>1)[0]+1);cl=max(clusters,key=len)
  r.append([len(cl)/(xmax-xmin+1),((cl[0]+cl[-1])*.5-xmin)/(xmax-xmin+1)])
 return r
res={}
for k in ['back','top']:
 i=keys.index(k);g=np.fromfile(cam/(k+'.f32'),'<f4').reshape(512,512,4)[:,:,3]>0;fg=np.array(Image.open(cam/(k+'-mask.png')).convert('L'))>245
 ref=np.asarray(Image.open(cam/(k+'-ref.png')).convert('RGB'));frac=np.linspace(.055,.175,30) if k=='back' else np.linspace(.28,.65,30)
 own=lens(orange(ref),fg,frac);rows={}
 for m in ['control','contradiccion']:
  a=np.asarray(Image.open(d/(m+'-color.png')).convert('RGB'))[:,i*512:(i+1)*512]
  v=lens(orange(a),g,frac);valid=[(u,w) for u,w in zip(own,v) if u is not None and w is not None];f=np.array([p[0] for p in valid]);t=np.array([p[1] for p in valid]);rows[m]={'observaciones':len(valid),'error_mediano_ancho_centro_frac':np.median(abs(t-f),axis=0).tolist(),'sesgo_mediano_ancho_frac':float(np.median(t[:,0]-f[:,0]))}
 res[k]=rows
(q/'anchura-casco.json').write_text(json.dumps(res,indent=2));print(res)
