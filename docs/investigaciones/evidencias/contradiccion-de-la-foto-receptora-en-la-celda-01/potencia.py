from pathlib import Path
import numpy as np,json,os,sys
from PIL import Image
from scipy.ndimage import distance_transform_edt as edt
h,m,o=(Path(os.environ[k]) for k in ('M11','M15','M17'));ctx={};exec((h/'pesos.py').read_text().split('meta={}')[0],ctx);views,cap,ks=ctx['views'],ctx['cap'],ctx['keys'];raw=ctx['raw'];bbox=ctx['bounds'];sources=[]
for i,k in enumerate(ks):
 im=np.asarray(Image.open(cap/(k+'.png')).convert('RGBA').resize((512,512),Image.Resampling.BICUBIC));a=im[:,:,3]>=245
 hit=(raw(k,'p')<.99999).any(2);lo,hw=bbox(hit);al,aw=bbox(a);ij=np.indices((512,512)).transpose(1,2,0);xy=np.rint((ij-lo)*aw/hw+al).astype('i').clip(0,511);y,x=xy.transpose(2,0,1);valid=(edt(hit)>2)&(edt(a)[y,x]>2);c=views[i][2].reshape(512,512,3)
 sources.append((valid&(np.linalg.norm(c-1/3,axis=2)>.10),views[i][0].reshape(512,512,3),views[i][1].reshape(512,512,3)))
er={}
for g in [32,64]:
 rr=np.fromfile(m/f'traje/{g}-rows.i32','<i4');w=np.fromfile(m/f'traje/{g}-neutro.u8','B').astype(bool);st=512//g;veto=np.zeros_like(w)
 for ii in np.flatnonzero(w):
  v=rr[ii]//(g*g);y,x=np.array(divmod(rr[ii]%(g*g),g))*st;sl=np.s_[y:y+st,x:x+st];cm,pm,nm=sources[v];yc,xc=y+st//2,x+st//2
  mask=cm[sl]&(np.sum(nm[sl]*nm[yc,xc],axis=2)>.9)&(np.linalg.norm(pm[sl]-pm[yc,xc],axis=2)<2*st/512)
  veto[ii]=(mask[:-1,:-1]&mask[1:,:-1]&mask[:-1,1:]&mask[1:,1:]).any()
 er[g]=np.zeros(6*g*g,'i');er[g][rr[w]]=1;er[g][rr[veto]]=2;(w&~veto).astype('B').tofile(o/f'traje/{g}-neutro.u8')
# QA downstream of the frozen maps.
sys.path.insert(0,str(m));from cotejo_dos_fotos import d,keys,coords,sample,rgb,score
data=np.load(d/'emisores-y-receptores-qa.npz');ims=[rgb(d/'control-color.png'),rgb(h/'traje/por-foto-color.png'),rgb(d/'acromatico-color.png')];doc={}
for name,v in [('left_back',1),('left_top',1),('front_right',3)]:
 ids=data[name];pos=data[name+'_label'];xy=coords(v,ids);vals=[score(sample(im[:,512*v:512*(v+1)],xy))>0 for im in ims];a,b,c=vals
 chosen=pos&a&~c if v==3 else (~pos)&~a&b&~c;ij=np.unique(np.rint(xy[chosen]).astype(int),axis=0);row={}
 for g in [32,64]:
  y,x=(ij//(512//g)).T;val=er[g][v*g*g+y*g+x];row[g]={'total':len(val),'acromatico_previo':int((val>0).sum()),'veto_por_contradiccion':int((val==2).sum())}
 doc[name]=row
(o/'medidas.json').write_text(json.dumps(doc,indent=2));print(doc)
