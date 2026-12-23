"""QA only: never read by Paint. Photographic transitions at 8 pixels, mutual correspondence and same UV, not the four-pixel witnesses of inference."""
from pathlib import Path
import numpy as np,json,hashlib,sys,os
from scipy.ndimage import distance_transform_edt as edt,map_coordinates
from scipy.spatial import cKDTree
from PIL import Image
o=Path(os.environ['M19']);k=sys.argv[1];d=o/k;md=json.loads((d/'procedencia.json').read_text());reg=Path(md['reg']);cap=Path(md['cap']);keys='front left back right top bottom'.split()
get=lambda f:np.asarray(Image.open(f).convert('RGB')).astype('f')
ch=lambda x:(x+3)/(x+3).sum(-1,keepdims=True)
data={}
for v in md['refs']:
 uv=np.fromfile(reg/(v+'.f32'),'<f4').reshape(-1,4);pos=np.fromfile(cap/(v+'-p.f32'),'<f4').reshape(-1,3);nn=np.fromfile(cap/(v+'-n.f32'),'<f4').reshape(-1,3)*2-1;nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-8)
 ph=ch(get(reg/(v+'-ref.png'))).reshape(-1,3);ms=np.array(Image.open(reg/(v+'-mask.png')).convert('L'))>245;safe=edt((uv[:,3]>0).reshape(512,512)&ms)>6
 ids=np.flatnonzero(safe);data[v]=(ids,cKDTree(pos[ids]),pos,uv,nn,ph)
if sys.argv[2]=='inscribir':
 rows={};nums={}
 for i,a in enumerate(keys):
  if a not in data:continue
  p,ta,x,u,na,pa=data[a]
  for b in keys[i+1:]:
   if b not in data:continue
   q,tb,y,w,nb,pb=data[b];da,iab=tb.query(x[p]);db,iba=ta.query(y[q]);match=q[iab];keep=(da<2.5/512)&(p[iba[iab]]==p)&(np.linalg.norm(u[p,:2]-w[match,:2],axis=1)<5/2048)&((na[p]*nb[match]).sum(1)>.94)
   mm=np.full(len(x),-1);mm[p[keep]]=match[keep];ends=[]
   for dy,dx in [(0,8),(8,0)]:
    vv=p[keep];yy,xx=np.divmod(vv,512);ok=(yy+dy<512)&(xx+dx<512);f=vv[ok];t=f+dy*512+dx;ok=(mm[t]>=0)&((na[f]*na[t]).sum(1)>.92)&(np.linalg.norm(x[f]-x[t],axis=1)<.05);f,t=f[ok],t[ok];s,h=mm[f],mm[t];A=pa[t]-pa[f];B=pb[h]-pb[s];la,lb=map(lambda arr:np.linalg.norm(arr,axis=1),(A,B));pos=(la>.045)&(lb>.045)&((A*B).sum(1)>.85*la*lb);neg=(la<.015)&(lb<.015);use=pos|neg;ends.extend(zip(f[use],t[use],s[use],h[use],pos[use]))
   name=a+'_'+b;rows[name]=np.asarray(ends,dtype='i').reshape(-1,5);n=rows[name][:,4].sum();nums[name]=[int(n),len(ends)-int(n)]
 np.savez(d/'bordes-qa.npz',**rows);(d/'inscripcion-bordes.json').write_text(json.dumps(nums,indent=2));print(nums);sys.exit()
from importlib import util
ctx={};exec((o/'qa_orco.py').read_text().split("keys='front")[0],ctx) if k=='orco' else None
# Compare only matched physical paired points; no regressor input.
assert k=='orco';atlas=ctx['t'];pix={}
for v in data:
 i=keys.index(v);uv=data[v][3];coords=np.stack([uv[:,1]*atlas.shape[0]-.5,uv[:,0]*atlas.shape[1]-.5]);a=np.stack([map_coordinates(c,coords,order=1,mode='nearest') for c in atlas.transpose(2,0,1)],1)
 pix[v]=[ch(a)]+[ch(get(d/(s+'-color.png'))[:,512*i:512*(i+1)]).reshape(-1,3) for s in ['control','espacial']]
for v in data:
 i=keys.index(v);pix[v].append(ch(get(Path(os.environ['M18'])/'orco/espacial-color.png')[:,512*i:512*(i+1)]).reshape(-1,3))
res={}
for name,rows in np.load(d/'bordes-qa.npz').items():
 a,b=name.split('_');f,t,s,h,label=rows.T;deltas=[];amps=[]
 for v,i,j in [(a,f,t),(b,s,h)]:
  true=data[v][-1][j]-data[v][-1][i];l=np.linalg.norm(true,axis=1)
  pred=np.stack([im[j]-im[i] for im in pix[v]]);dl=(pred*true).sum(2)/np.maximum(l,1e-10);deltas.append(dl>.5*l);amps.append(np.linalg.norm(pred,axis=2))
 both=deltas[0]&deltas[1];bad=(amps[0]>.045)|(amps[1]>.045)
 p,c,h,b=both;y=label==1;f0,f1,f2,f3=bad;n=~y
 res[name]={k:int(z.sum()) for k,z in {'ganadas_por_las_dos':y&~c&h&b,'solo_H18':y&~c&b&~h,'solo_H19':y&~c&h&~b,'apr_y_no_tratadas':y&p&~h&~b,'no_apr_y_ambas_si':y&~p&h&b,'falsos_nuevos_H19':n&~f1&f2,'falsos_retirados_H19':n&f1&~f2}.items()}
(d/'interseccion-con-H18.json').write_text(json.dumps(res,indent=2));print({k:sum(v[k] for v in res.values()) for k in next(iter(res.values()))})
