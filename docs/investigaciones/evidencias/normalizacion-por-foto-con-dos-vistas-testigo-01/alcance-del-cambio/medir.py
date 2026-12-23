from pathlib import Path
import numpy as np,sys,json,os
from scipy.ndimage import distance_transform_edt as edt
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(os.environ['M11'])));from cotejo_dos_fotos import d,cam,keys,rgb,coords,sample,score
z,m=(Path(os.environ[k]) for k in ('Z','M11'));dest=m/'alcance-del-cambio';cap=z/'traje-seis-desde-shape-factorial-01/g4-s1714655987/paint/initial-conditioning'
S=np.zeros((6,512,512),bool);geom=[]
for g in [32,64]:
 ii=np.fromfile(d/f'{g}-rows.i32','<i4');a=np.zeros(6*g*g,bool);a[ii]=1;S|=a.reshape(6,g,g).repeat(512//g,1).repeat(512//g,2)
for i,k in enumerate(keys):
 uv=np.fromfile(cam/(k+'.f32'),'<f4').reshape(512,512,4);p=np.fromfile(cap/(k+'-p.f32'),'<f4').reshape(512,512,3);nn=np.fromfile(cap/(k+'-n.f32'),'<f4').reshape(512,512,3)*2-1;n=nn/np.maximum(np.linalg.norm(nn,axis=2,keepdims=True),1e-8)
 ok=edt(uv[:,:,3]>0)>2;geom.append((p.reshape(-1,3),n.reshape(-1,3),uv[:,:,:2].reshape(-1,2),ok.ravel()))
sp=[];sn=[];su=[]
for i,(p,n,uv,ok) in enumerate(geom):
 take=S[i].ravel()&ok;sp.extend(p[take]);sn.extend(n[take]);su.extend(uv[take])
sp,sn,su=map(np.asarray,(sp,sn,su));tree=cKDTree(sp);cover=[]
# k=8 candidates allows a nearer different chart not to hide a valid neighbour. No photometric input.
for i,(p,n,u,ok) in enumerate(geom):
 out=np.zeros(len(ok),bool);ids=np.flatnonzero(ok);ds,ix=tree.query(p[ids],k=8)
 out[ids]=((ds<.003)&(np.sum(sn[ix]*n[ids,None,:],axis=2)>.94)&(np.linalg.norm(su[ix]-u[ids,None,:],axis=2)<5/2048)).any(1);cover.append(out.reshape(512,512))
pics=[rgb(d/(a+'-color.png')) for a in ('control','por-foto')];doc={};lb={}
for i,k in enumerate(keys):
 ref=rgb(cam/(k+'-ref.png'));fg=np.array(__import__('PIL.Image',fromlist=['Image']).open(cam/(k+'-mask.png')).convert('L'))>245;uv=np.fromfile(cam/(k+'.f32'),'<f4').reshape(512,512,4);safe=edt((uv[:,:,3]>0)&fg)>4
 V=lambda a:score(a.reshape(-1,3)).reshape(512,512)>0
 label=V(ref);old,new=[V(a[:,i*512:(i+1)*512])==label for a in pics];row={}
 for tag,group in [('gana',safe&new&~old),('pierde',safe&old&~new)]:
  row[tag]=[int(group.sum()),int((group&S[i]).sum()),int((group&cover[i]).sum())]
 doc[k]=row
data=np.load(d/'emisores-y-receptores-qa.npz')
for a,b in [(1,2),(1,4)]:
 name=keys[a]+'_'+keys[b];ii=data[name];pos=data[name+'_label'];xy=coords(a,ii);bad=(~pos)&(score(sample(pics[0][:,512*a:512*(a+1)],xy))<=0)&(score(sample(pics[1][:,512*a:512*(a+1)],xy))>0);xy=np.unique(np.rint(xy[bad]).astype(int),axis=0);y,x=xy.T;lb[name]=[len(xy),int(S[a,y,x].sum()),int(cover[a][y,x].sum())]
(dest/'resultado.json').write_text(json.dumps({'columnas':['n','en-fila-propia','en-superficie-de-alguna-fila'],'pixeles':doc,'falsos-perfil-izquierdo':lb},indent=2));print(doc,lb)
