"""QA only. What colour was actually enrolled at the centre of rows overlapping the known left-side false positives?"""
from pathlib import Path
import numpy as np,sys,json,os
from PIL import Image
m=Path(os.environ['M11']);ctx={};exec((m/'pesos.py').read_text().split('meta={}')[0],ctx)
sys.path.insert(0,str(m));from cotejo_dos_fotos import d,cam,keys,rgb,coords,sample,score
cap=ctx['cap'];views=ctx['views'];raw=[]
for k in keys[:4]:
 im=np.asarray(Image.open(cap/(k+'.png')).convert('RGBA').resize((512,512),Image.Resampling.BICUBIC));a=im[:,:,3]>=245
 hit=(ctx['raw'](k,'p')<.99999).any(2);lo,hw=ctx['bounds'](hit);al,aw=ctx['bounds'](a);ij=np.indices((512,512)).transpose(1,2,0);xy=np.rint((ij-lo)*aw/hw+al).astype('i').clip(0,511);y,x=xy.transpose(2,0,1)
 raw.append(im[y,x,:3].reshape(-1,3).astype('f'))
data=np.load(d/'emisores-y-receptores-qa.npz');pics=[rgb(d/(a+'-color.png'))[:,512:1024] for a in ('control','por-foto')];summary={};detail=[]
for tail in ['back','top']:
 name='left_'+tail;ids=data[name];pos=data[name+'_label'];xy=coords(1,ids);bad=(~pos)&(score(sample(pics[0],xy))<=0)&(score(sample(pics[1],xy))>0);xy=np.unique(np.rint(xy[bad]).astype(int),axis=0);row={}
 for g in [32,64]:
  rr=np.fromfile(d/f'{g}-rows.i32','<i4');ww=np.fromfile(d/f'{g}-pesos.f32','<f4').reshape(-1,4);ind={int(q):j for j,q in enumerate(rr)}
  step=512//g;counts={'no_directo':0,'ambas_naranja':0,'ambas_no_naranja':0,'mixto':0};seen=set()
  for y,x in xy:
   r0,c0=np.array([y,x])//step;idx=g*g+r0*g+c0
   if idx not in ind:counts['no_directo']+=1;continue
   j=ind[idx];u=(r0*step+step//2)*512+c0*step+step//2;names=np.flatnonzero(ww[j]>0);ss=[]
   for v in names:
    if v==1:pt=u
    else:
     p,n,c,ok,px,tree=views[v];sd,tp=tree.query(views[1][0][u]);pt=px[tp]
    ss.append(float(score(raw[v][pt:pt+1])[0]))
   sh='ambas_naranja' if min(ss)>0 else 'ambas_no_naranja' if max(ss)<=0 else 'mixto';counts[sh]+=1;seen.add(idx);detail.append([name,g,int(y),int(x),int(idx),[keys[v] for v in names],ss])
  row[g]={'pixelCounts':counts,'filas_unicas':len(seen)}
 summary[name]=row
out=m/'alcance-del-cambio';(out/'colores-de-las-filas.json').write_text(json.dumps({'resumen':summary,'datos':detail},indent=2));print(summary)
