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
 for x in xs:
  ranges={}
  for k,ar in stages.items():
   f=(ch(ar[ys,x,None])[:,0,0]>=split)&good[ys,x];ii=ys[f];bl=np.split(ii,np.where(np.diff(ii)>1)[0]+1);valid=[b for b in bl if len(b)>=4 and b[0]>ys[0] and b[-1]<ys[-1]]
   if valid:
    b=max(valid,key=len);ranges[k]=np.array([b[0],b[-1],len(b),(b[0]+b[-1])/2])
  if 'foto' not in ranges:continue
  for k in stages:
   if k in ranges:rows[k].append(ranges[k]-ranges['foto'])
   else:excluded[k]+=1
 doc[v]={'columns':len(rows['foto']),'threshold_photo':float(split),'measures':{k:{'columns':len(l),'missing':excluded[k],'median_signed_top_bottom_width_center':np.median(l,0).tolist() if l else None,'mae_top_bottom_width_center':np.mean(abs(np.array(l)),axis=0).round(2).tolist() if l else None} for k,l in rows.items()}}
(m/'doble-borde.json').write_text(json.dumps(doc,indent=2));print({v:{k:rr['median_signed_top_bottom_width_center'] for k,rr in r['measures'].items()} for v,r in doc.items()})
