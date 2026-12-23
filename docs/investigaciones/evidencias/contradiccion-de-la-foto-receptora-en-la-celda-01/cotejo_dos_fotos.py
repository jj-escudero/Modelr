from pathlib import Path
import numpy as np,json,hashlib,os,sys,io,struct
from PIL import Image
from scipy.ndimage import distance_transform_edt as edt,map_coordinates
z=Path(os.environ['Z']);o=Path(os.environ['M17']);d=o/'traje';base=z/'traje-seis-desde-shape-factorial-01';j=base/'g6-s1714655987/paint';cam=base/'camaras-de-soporte';keys='front left back right top bottom'.split()
bits=base/'observaciones-por-superficie.u8';idx=j/'index.bin';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();meta=json.loads((base/'superficie.json').read_text())
assert sha(bits)==meta['maskSHA'] and sha(idx)==meta['indexSHA'] and sha(cam/'registration.json')==meta['registration']
ids=np.fromfile(idx,'<i4');vis=np.fromfile(bits,'B')
def score(a):
 r,g,b=a.T;return np.minimum.reduce([r-g-27,g-b-8,r-1.5*np.maximum(b,1)])
def sample(a,yx):return np.stack([map_coordinates(c,yx.T,order=1,mode='nearest',prefilter=False) for c in a.transpose(2,0,1)],axis=1)
rgb=lambda f:np.asarray(Image.open(f).convert('RGB')).astype('f')
def coords(i,ii):return np.memmap(j/f'obs{i}.bin',mode='r',dtype='<f4',shape=(len(ids),3))[ii,:2]
def freeze():
 entries={};pop={}
 for a,k in enumerate(keys):
  for b in range(a+1,len(keys)):
   t=keys[b];ii=np.flatnonzero(((vis>>(a))&1)&((vis>>b)&1));sg=[];dist=[]
   for n,name in [(a,k),(b,t)]:
    ph=rgb(cam/(name+'-ref.png'));o2=score(ph.reshape(-1,3)).reshape(512,512)>0;xy=coords(n,ii)
    sg.append(score(sample(ph,xy)));dist.append(map_coordinates(np.where(o2,edt(o2),-edt(~o2)),xy.T,order=1))
   # Enroll only definite pigment in BOTH original photographs, or definite absence near its boundary in BOTH.
   ok=((sg[0]>5)&(sg[1]>5))|((sg[0]<-5)&(sg[1]<-5))
   ok&=(np.maximum(abs(dist[0]),abs(dist[1]))<=15)&(np.minimum(abs(dist[0]),abs(dist[1]))>=2)
   name=k+'_'+t;ia=ii[ok];pos=sg[0][ok]>0;entries[name]=ia;entries[name+'_label']=pos;pop[name]=[int(pos.sum()),int((~pos).sum())]
 np.savez(d/'emisores-y-receptores-qa.npz',**entries);(d/'inscripcion-qa.json').write_text(json.dumps({'counts':pop,'sha':sha(d/'emisores-y-receptores-qa.npz'),'mask':sha(bits),'separateRGB':True},indent=2));print(pop)
def assess():
 assert sha(d/'emisores-y-receptores-qa.npz')==json.loads((d/'inscripcion-qa.json').read_text())['sha']
 data=np.load(d/'emisores-y-receptores-qa.npz');pics=[rgb(d/(a+'-color.png')) for a in ('control','contradiccion')];res={}
 for a,k in enumerate(keys):
  for b in range(a+1,len(keys)):
   name=k+'_'+keys[b];ii=data[name];pos=data[name+'_label'];row={}
   if not len(ii):continue
   yes=[]
   for pic in pics:
    y=np.stack([score(sample(pic[:,i*512:(i+1)*512],coords(i,ii)))>0 for i in [a,b]])
    yes.append(y==pos)
   for label,mask in [('naranja',pos),('sin_naranja',~pos)]:
    old,new=yes;row[label]={'size':int(mask.sum()),'ganan_ambas_o_una_sin_perder_otra':int((mask&(new.sum(0)>old.sum(0))).sum()),'pierden':int((mask&(new.sum(0)<old.sum(0))).sum()),'correctas_ambas_control':int((mask&old.all(0)).sum()),'correctas_ambas_h17':int((mask&new.all(0)).sum())}
   res[name]=row
 (d/'acuerdo-fotografico.json').write_text(json.dumps(res,indent=2));print(res)
if __name__=='__main__': {'congelar':freeze,'medir':assess}[sys.argv[1]]()
