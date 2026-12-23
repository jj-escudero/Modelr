"""QA de la banda clara de la túnica; NUNCA máscara de entrada. Identificar color y altura sólo en la foto y luego fijarlos."""
from pathlib import Path
import numpy as np,json,os
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,distance_transform_edt
m,h,o=map(Path,[os.environ['GA'],os.environ['M18'],os.environ['M21']]);cc={};exec((m/'hitos.py').read_text().split("for k in ('orco'")[0],cc);tex=cc['glb'](cc['d']/next(n for n in cc['pr'] if cc['ctx']['cases']['orco'][1] in n))[1]*255
p=h/'orco';md=json.loads((p/'procedencia.json').read_text());reg=Path(md['reg']);doc={}
for i,v in enumerate(['front','left','back','right']):
 uv=np.fromfile(reg/(v+'.f32'),'<f4').reshape(512,512,4);good=distance_transform_edt((uv[:,:,3]>0)&(np.array(Image.open(reg/(v+'-mask.png')).convert('L'))>245))>5
 sample=np.stack([uv[:,:,1]*tex.shape[0]-.5,uv[:,:,0]*tex.shape[1]-.5]);material=np.stack([map_coordinates(c,sample,order=1,mode='nearest') for c in tex.transpose(2,0,1)],2)
 stages={'foto':np.asarray(Image.open(reg/(v+'-ref.png')).convert('RGB')).astype('f'),'aprobado':material}
 for tag,root,f in [('nativo',p,'control'),('H18',p,'espacial'),('H19',Path(os.environ['M19'])/'orco','espacial'),('H21',o/'orco','espacial')]:
  if (root/(f+'-color.png')).exists():stages[tag]=np.asarray(Image.open(root/(f+'-color.png')).convert('RGB')).astype('f')[:,512*i:512*(i+1)]
 # Waist hem physically around row 270. Sample full visible run across it, fixed independently of any treatment.
 ys=np.arange(246,299);xs=np.where(good[265:281].all(0))[0]
 if not len(xs):continue
 photo=stages['foto'];ch=lambda x:(x+3)/(x+3).sum(2,keepdims=True)
 cr=ch(photo);sig=cr[ys[:,None],xs];# cream vs green: red relative to blue+green, select by per-camera two populations without using candidates
 val=sig[:,:,0];c0,c1=np.percentile(val,[20,85])
 for _ in range(8):
  split=(c0+c1)/2;c0,c1=val[val<split].mean(),val[val>=split].mean()
 split=(c0+c1)/2;rows={k:[] for k in stages};excluded={k:0 for k in stages}
 cap=Path(md['cap']);normal=np.fromfile(cap/(v+'-n.f32'),'<f4').reshape(512,512,3)*2-1;normal/=np.maximum(np.linalg.norm(normal,axis=2,keepdims=True),1e-8)
 # Change of surface orientation over four screen pixels and matching far-side control.
 angle=np.degrees(np.arccos(np.clip((np.roll(normal,2,axis=0)*np.roll(normal,-2,axis=0)).sum(2),-1,1)));shape=[[],[]]
 for x in xs:
  ranges={}
  for k,ar in stages.items():
   f=(ch(ar[ys,x,None])[:,0,0]>=split)&good[ys,x];ii=ys[f];bl=np.split(ii,np.where(np.diff(ii)>1)[0]+1);valid=[b for b in bl if len(b)>=4 and b[0]>ys[0] and b[-1]<ys[-1]]
   if valid:
    b=max(valid,key=len);ranges[k]=np.array([b[0],b[-1],len(b),(b[0]+b[-1])/2])
  if 'foto' not in ranges:continue
  if 'nativo' in ranges:
   f,n=ranges['foto'],ranges['nativo']
   for edge in [0,1]:
    yf,yn=map(int,(f[edge],n[edge]));yo=2*yf-yn
    if abs(yf-yn)<2 or not good[min(yf,yn,yo)-3:max(yf,yn,yo)+4,x].all():continue
    values=[float(angle[yy-1:yy+2,x].max()) for yy in (yf,yn,yo)];shape[edge].append(values)
  for k in stages:
   if k in ranges:rows[k].append(ranges[k]-ranges['foto'])
   else:excluded[k]+=1
 doc[v]={}
 for edge,z in zip(['superior','inferior'],shape):
  if z:
   ar=np.array(z);peak=ar[:,1]>np.maximum(ar[:,0],ar[:,2])+5
   doc[v][edge]={'columnas':len(z),'mediana_grados_foto_prediccion_opuesta':np.median(ar,0).round(2).tolist(),'prediccion_supera_ambas_en_5_grados':int(peak.sum()),'foto_supera_prediccion_en_5_grados':int((ar[:,0]>ar[:,1]+5).sum())}
(m/'ancla-de-forma.json').write_text(json.dumps(doc,indent=2));print(doc)
