"""QA only: never read by Paint. Photographic transitions at 8 pixels, mutual correspondence and same UV, not the four-pixel witnesses of inference."""
from pathlib import Path
import numpy as np,json,hashlib,sys,os
from scipy.ndimage import distance_transform_edt as edt,map_coordinates
from scipy.spatial import cKDTree
from PIL import Image
o=Path(os.environ['M18']);k=sys.argv[1];d=o/k;md=json.loads((d/'procedencia.json').read_text());reg=Path(md['reg']);cap=Path(md['cap']);keys='front left back right top bottom'.split()
get=lambda f:np.asarray(Image.open(f).convert('RGB')).astype('f')
ch=lambda x:(x+3)/(x+3).sum(-1,keepdims=True)
data={}
for v in md['refs']:
 uv=np.fromfile(reg/(v+'.f32'),'<f4').reshape(-1,4);pos=np.fromfile(cap/(v+'-p.f32'),'<f4').reshape(-1,3);nn=np.fromfile(cap/(v+'-n.f32'),'<f4').reshape(-1,3)*2-1;nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-8)
 ph=ch(get(reg/(v+'-ref.png'))).reshape(-1,3);ms=np.array(Image.open(reg/(v+'-mask.png')).convert('L'))>245;safe=edt((uv[:,3]>0).reshape(512,512)&ms)>6
 ids=np.flatnonzero(safe);data[v]=(ids,cKDTree(pos[ids]),pos,uv,nn,ph)
dest=Path(os.environ['PH'])/k;dest.mkdir(exist_ok=True)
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
 np.savez(dest/'bordes-qa.npz',**rows);(dest/'inscripcion-bordes.json').write_text(json.dumps(nums,indent=2));print(nums);sys.exit()
j=Path(md['j']);ar=get(j/'decoder-color.png');cols={v:ch(ar[:,512*keys.index(v):512*(keys.index(v)+1)]) for v in data};res={}
for pair,rows in np.load(dest/'bordes-qa.npz').items():
 a,b=pair.split('_');f,t,s,h,label=rows[rows[:,4]==1].T;score=[];use=np.ones(len(f),bool)
 if not len(f):continue
 for v,u,w in [(a,f,t),(b,s,h)]:
  _,_,p,uv,n,ph=data[v];delta=ph[w]-ph[u];amp=np.linalg.norm(delta,axis=1);axis=delta/amp[:,None];c=cols[v]
  ux=np.array(np.divmod(u,512)).T;wx=np.array(np.divmod(w,512)).T
  masks=np.zeros(len(p),bool);masks[data[v][0]]=True
  ds=[];foto=[]
  for frac in [0,-.5,.5]:
   ends=[];pe=[]
   for ix,yx in [(u,ux),(w,wx)]:
    cc=yx+frac*(wx-ux);nearest=np.rint(cc).astype(int);valid=((nearest>=0)&(nearest<512)).all(1);id2=nearest[:,0].clip(0,511)*512+nearest[:,1].clip(0,511)
    use&=valid&masks[id2]&((n[ix]*n[id2]).sum(1)>.94)&(np.linalg.norm(p[ix]-p[id2],axis=1)<.035)&(np.linalg.norm(uv[ix,:2]-uv[id2,:2],axis=1)<.05)
    pe.append(np.stack([map_coordinates(ph[:,z].reshape(512,512),cc.T,order=1,mode='nearest') for z in range(3)],1))
    ends.append(np.stack([map_coordinates(c[:,:,z],cc.T,order=1,mode='nearest') for z in range(3)],1))
   foto.append(((pe[1]-pe[0])*axis).sum(1)/amp)
   ds.append(((ends[1]-ends[0])*axis).sum(1)/amp)
  use &= (foto[0]>1.1*np.maximum(foto[1],foto[2]))
  score.append(np.stack(ds,1))
 row={}
 for i,(l,r) in enumerate([(score[0],score[1]),(score[1],score[0])]):
  fail=(l[:,0]<=.5)&(r[:,0]<=.5)&use;nom=1+np.argmax(l[:,1:],axis=1);nn=np.arange(len(nom));sel=fail&(l[nn,nom]>.5);wins=r[nn,nom]>.5;inv=r[nn,3-nom]>.5
  cells=(np.array(np.divmod([f,s][i],512)).T//16);block=lambda mask:len(np.unique(cells[mask],axis=0));row[[a,b][i]]={'bloques16_con_nominacion':block(sel),'bloques16_con_acierto':block(sel&wins),'bloques16_con_inverso':block(sel&inv),'admisibles':int(use.sum()),'fallan_ambas':int(fail.sum()),'nominadas':int(sel.sum()),'recuperadas_en_otra':int((sel&wins).sum()),'direccion_invertida':int((sel&inv).sum()),'solo_correcta':int((sel&wins&~inv).sum()),'solo_invertida':int((sel&~wins&inv).sum())}
 res[pair]=row
(dest/'fase-con-pico-fotografico.json').write_text(json.dumps(res,indent=2));print(k,{key:sum(rr[key] for r in res.values() for rr in r.values()) for key in next(iter(next(iter(res.values())).values()))})
