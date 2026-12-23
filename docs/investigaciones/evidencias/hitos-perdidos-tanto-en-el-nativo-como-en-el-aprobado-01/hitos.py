from pathlib import Path
import numpy as np,json,os
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,uniform_filter
h,m,ph=map(Path,[os.environ['M18'],os.environ['GA'],os.environ['PH']]);ctx={};exec((Path(os.environ['M10'])/'estudio.py').read_text().split('def case(name)')[0],ctx);pr,d,glb=ctx['pr'],ctx['d'],ctx['glb'];keys='front left back right top bottom'.split()
ch=lambda a:(a+3)/(a+3).sum(2,keepdims=True)
for k in ('orco','robot','traje'):
 md=json.loads((h/k/'procedencia.json').read_text());j=Path(md['j']);reg=Path(md['reg']);best=next(n for n in pr if ctx['cases'][k][1] in n);geom,tex,sha=glb(d/best);tex*=255;parent=glb(j/'parent/checkpoint.glb')[0];assert sha==pr[best] and all(geom[k]==parent[k] for k in ('POSITION','INDEX','TEXCOORD_0'))
 sheet=np.array(Image.open(j/'decoder-color.png').convert('RGB')).astype('f');imgs={};signals={};counts={};samples={v:[] for v in md['refs']}
 for v in md['refs']:
  i=keys.index(v);uv=np.fromfile(reg/(v+'.f32'),'<f4').reshape(512,512,4);co=np.stack([uv[:,:,1]*tex.shape[0]-.5,uv[:,:,0]*tex.shape[1]-.5]);al=np.stack([map_coordinates(c,co,order=1,mode='nearest') for c in tex.transpose(2,0,1)],2);al[uv[:,:,3]<=0]=255;imgs[v]=[np.array(Image.open(reg/(v+'-ref.png')).convert('RGB')).astype('f'),al,sheet[:,512*i:512*(i+1)]];signals[v]=[ch(a).reshape(-1,3) for a in imgs[v]]
 for pair,rows in np.load(ph/k/'bordes-qa.npz').items():
  a,b=pair.split('_');f,t,s,u,_=rows[rows[:,4]==1].T;raw=[];loss=[]
  for v,l,r in [(a,f,t),(b,s,u)]:
   ds=[im[r]-im[l] for im in signals[v]];gt=ds[0];amp=np.linalg.norm(gt,axis=1);raw.append(amp);loss.append(np.stack([(gt*val).sum(1)/amp**2<=.5 for val in ds[1:]]))
  if not len(f):continue
  # The SAME side must have confirmed contrast below half strength in the best and in native.
  fail=[z.all(0) for z in loss];both=fail[0]&fail[1];counts[pair]={'n':len(f),'fallo_mismo_lado':int((fail[0]|fail[1]).sum()),'fallo_en_dos_lados':int(both.sum())}
  for v,l,r,c,w,lo,hi in [(a,f,t,0,b,s,u),(b,s,u,1,a,f,t)]:
   for idx in np.flatnonzero(fail[c]):samples[v].append((int(l[idx]),int(r[idx]),w,int(lo[idx]),int(hi[idx]),float(min(raw[0][idx],raw[1][idx]))))
 chosen=[];excluded={v:np.zeros((512,512),bool) for v in samples}
 for iteration in range(3):
  bests=[]
  for v,rows in samples.items():
   im=np.zeros((512,512));ij=np.array([np.divmod(r[0],512) for r in rows]).reshape(-1,2)
   if not len(ij):continue
   valid=~excluded[v][ij[:,0],ij[:,1]];np.add.at(im,tuple(ij[valid].T),1);den=uniform_filter(im,size=33)*1089;y,x=np.unravel_index(den.argmax(),den.shape);near=(abs(ij[:,0]-y)<=16)&(abs(ij[:,1]-x)<=16)&valid
   if near.any():
    r=max((z for z,keep in zip(rows,near) if keep),key=lambda q:q[5]);bests.append((int(near.sum()),v,r))
  if not bests:break
  n,v,r=max(bests);yy,xx=np.divmod(r[0],512);Y,X=np.indices((512,512));excluded[v]|=(abs(Y-yy)<55)&(abs(X-xx)<55);w=r[2];yy,xx=np.divmod(r[3],512);excluded[w]|=(abs(Y-yy)<55)&(abs(X-xx)<55);chosen.append((n,v,r))
 out=Image.new('RGB',(6*150,max(1,len(chosen))*178),'white');dr=ImageDraw.Draw(out)
 for row,(n,v,r) in enumerate(chosen):
  for col,(w,id) in enumerate([(v,r[0]),(r[2],r[3])]):
   y,x=np.divmod(id,512)
   for step,ar in enumerate(imgs[w]):
    box=(int(x)-31,int(y)-27,int(x)+32,int(y)+28);pic=Image.fromarray(np.uint8(ar)).crop(box).resize((146,129),Image.Resampling.NEAREST);off=(3*col+step)*150;out.paste(pic,(off,row*178));dr.text((off,row*178+131),k+' '+w+' '+['foto','mejor','nativo'][step],fill='black');dr.text((off,row*178+149),str((int(x),int(y))),fill='black')
 (m/(k+'.json')).write_text(json.dumps({'conteos':counts,'muestras_qa':chosen},indent=2));out.save(m/(k+'.jpg'),quality=96);print(k,[(n,v,r[2]) for n,v,r in chosen])
