from pathlib import Path
import numpy as np,json,os,sys
from scipy.ndimage import map_coordinates
from PIL import Image,ImageDraw
m,h,ph,ga=map(Path,[os.environ[n] for n in ('M28','M18','PH','GA')]);k=sys.argv[1];r=m/k;md=json.loads((r/'procedencia.json').read_text());j=Path(md['j']);reg=Path(md['reg']);cap=Path(md['cap']);win=json.loads((r/'ventanas.json').read_text());keys='front left back right top bottom'.split()
ctx={};exec((Path(os.environ['M10'])/'estudio.py').read_text().split('def case(name)')[0],ctx);pr,d0,glb=ctx['pr'],ctx['d'],ctx['glb'];best=next(n for n in pr if ctx['cases'][k][1] in n);g,tex,hh=glb(d0/best);assert hh==pr[best];tex*=255;gp=glb(j/'parent/checkpoint.glb')[0];assert all(g[c]==gp[c] for c in ('POSITION','INDEX','TEXCOORD_0'))
native=np.array(Image.open(j/'decoder-color.png').convert('RGB')).astype('f')
def sample(im,coords):return np.stack([map_coordinates(c,coords,order=1,mode='nearest',prefilter=False) for c in im.transpose(2,0,1)],-1)
def chrom(im):return (im+3)/(im+3).sum(2,keepdims=True)
def rgb(p):return np.asarray(Image.open(p).convert('RGB')).astype('f')
conversion={};support={};raws={};views={};maps={}
for v in md['refs']:
 i=keys.index(v);uv=np.fromfile(reg/(v+'.f32'),'f').reshape(512,512,4);pos=np.fromfile(cap/(v+'-p.f32'),'f').reshape(512,512,3);fine=np.fromfile(r/(v+'-p.f32'),'f').reshape(512,512,3)
 ok=(fine<.99999).any(2);y,x=np.where(ok);idx=np.arange(0,len(y),23);A=np.c_[fine[y[idx],x[idx]],np.ones(len(idx))];B=np.c_[y[idx],x[idx]];w=np.linalg.lstsq(A,B,rcond=None)[0];err=abs(A@w-B);assert np.quantile(err,.99)<.12 and err.max()<1
 coords=(pos@w[:3]+w[3]).transpose(2,0,1);valid=(pos<.99999).any(2);valid&=((coords>=32)&(coords<=479)).all(0)
 # Independently check surface actually seen in the crop, not a new occluder at another pixel scale.
 dp=np.linalg.norm(sample(fine,coords)-pos,axis=2);valid&=dp<.003
 support[v]=valid.ravel();conversion[v]={'reprojection_p99':float(np.quantile(err,.99)),'pixels':int(valid.sum()),'error3d_p95':float(np.percentile(dp[valid],95))}
 yx=[uv[:,:,1]*tex.shape[0]-.5,uv[:,:,0]*tex.shape[1]-.5];a=sample(tex,np.array(yx));a[uv[:,:,3]<=0]=255
 raws[v]=[rgb(reg/(v+'-ref.png')),a,native[:,i*512:(i+1)*512]];maps[v]=coords
if not (r/'ventana-color.png').exists():print('calibracion',conversion,flush=True)
else:
 cand=rgb(r/'ventana-color.png')
 for v in md['refs']:
  i=keys.index(v);coords=maps[v];tile=cand[:,512*i:512*(i+1)]
  # Same nominal footprint as the 512 control: average four subpixel samples (fine pitch).
  c=sum(sample(tile,coords+np.array([dy,dx])[:,None,None]) for dx in [-.5,.5] for dy in [-.5,.5])*.25;raws[v].append(c);views[v]=[chrom(im).reshape(-1,3) for im in raws[v]]
metrics={}
def evaluate(grp,groups):
 S=np.zeros(4,'i');N=0;changes=np.zeros(2,'i')
 for a,b,ls,kind in groups:
  f,t,s,z=ls.T;keep=support[a][f]&support[a][t]&support[b][s]&support[b][z];N+=int(keep.sum())
  if not views:continue
  votes=[]
  for v,l,rr in [(a,f[keep],t[keep]),(b,s[keep],z[keep])]:
   ds=np.stack([u[rr]-u[l] for u in views[v]]);gt=ds[0];votes.append(np.linalg.norm(ds,axis=-1)>.045 if kind=='ausencia' else (gt*ds).sum(-1)>.5*(gt*gt).sum(-1))
  vote=votes[0]|votes[1] if kind=='ausencia' else votes[0]&votes[1];S+=vote.sum(1);changes+=np.array([(~vote[2]&vote[3]).sum(),(vote[2]&~vote[3]).sum()])
 metrics[grp]=[N,*map(int,S[1:]),*map(int,changes)]
for cat,label in [('positivas',1),('ausencia',0)]:
 evaluate(cat,[(key.split('_')[0],key.split('_')[1],ar[ar[:,4]==label,:4],cat) for key,ar in np.load(ph/k/'bordes-qa.npz').items()])
for cat in ['perdidas','conservadas']:
 evaluate(cat,[(*key.split('_')[:2],ar,cat) for key,ar in np.load(Path(os.environ['M25'])/(k+'-inscripcion-qa.npz')).items() if key.endswith('_'+cat)])
print(metrics,flush=True)
if not views:sys.exit(0)
(r/'cotejo.json').write_text(json.dumps({'columnas':['n','mejor','nativo','ventana','nativo_no_ventana_si','nativo_si_ventana_no'],'medidas':metrics,'camara':conversion},indent=2))
# Contact sheet uses landmarks registered before the experiment. Gray outside the physical crop.
rows=json.loads((ga/(k+'.json')).read_text())['muestras_qa'];sheet=Image.new('RGB',(8*124,len(rows)*152),'white');dr=ImageDraw.Draw(sheet)
for li,(_,v,row) in enumerate(rows):
 for half,(vv,ix) in enumerate([(v,row[0]),(row[2],row[3])]):
  y,x=divmod(ix,512)
  for n,a in enumerate(raws[vv]):
   if n==3:a=np.where(support[vv].reshape(512,512,1),a,185)
   pos=(half*4+n)*124;box=(x-30,y-29,x+31,y+30);pic=Image.fromarray(np.uint8(a.clip(0,255))).crop(box).resize((122,118),Image.Resampling.NEAREST);sheet.paste(pic,(pos,li*152));dr.text((pos,li*152+121),vv+' / '+['foto','mejor','base','ventana'][n],fill='black')
sheet.save(r/'hitos.jpg',quality=97)
