from pathlib import Path
import numpy as np,os,json,hashlib,itertools
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt as edt
from PIL import Image
z,m,t=(Path(os.environ[k]) for k in ('Z','M12','T'));cases={'robot':t/'robot','orco':t/'orco','traje':z/'traje-seis-desde-shape-factorial-01/g4-s1714655987/paint/initial-conditioning'}
def bbox(a):
 y,x=np.where(a);return np.array([y.min(),x.min()]),np.array([np.ptp(y),np.ptp(x)])
def normalized(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
report={};lines=[]
for name,cap in cases.items():
 o=m/name;o.mkdir();views={}
 want=['left','back','right']+(['top','bottom'] if name=='robot' else [])
 trace=json.loads((cap/('native-start.json' if name=='traje' else 'inicio-recalculado.json')).read_text())
 for k in want:
  ff=cap/(k+'.png');assert hashlib.sha256(ff.read_bytes()).hexdigest()==trace['files'][ff.name]
  ph=np.asarray(Image.open(ff).convert('RGBA').resize((512,512),Image.Resampling.BICUBIC));a=ph[:,:,3]>=245
  p=np.fromfile(cap/(k+'-p.f32'),'<f4').reshape(512,512,3);n=normalized(np.fromfile(cap/(k+'-n.f32'),'<f4').reshape(512,512,3)*2-1);hit=(p<.99999).any(2);lo,hw=bbox(hit);al,aw=bbox(a)
  c=ph[:,:,:3].astype('f')+3;c/=c.sum(2,keepdims=True)
  c=c.reshape(64,8,64,8,3).mean((1,3));f=c.reshape(32,2,32,2,3).mean((1,3)).repeat(2,0).repeat(2,1);dr=c-f
  cy,cx=np.mgrid[:64,:64]*8+4;xy=np.stack([cy,cx],-1);pix=np.rint((xy-al)*hw/aw+lo).astype(int).clip(0,511);y,x=pix.transpose(2,0,1)
  # Exclude source centres with a mixed alpha parent. Contours of geometry are not material.
  parent=(a.reshape(32,16,32,16).mean((1,3))>.98).repeat(2,0).repeat(2,1)
  ok=parent&(edt(hit)[y,x]>4)&(np.linalg.norm(dr,axis=2)>.012)
  # Cell radius for native photos is ~8 px; obtain a pixel-level witness first; no alignment using pigment.
  valid=hit&(edt(hit)>4);vi=np.flatnonzero(valid)
  views[k]=dict(xyz=p[y,x].reshape(-1,3),n=n[y,x].reshape(-1,3),ok=ok.ravel(),c=c.reshape(-1,3),d=dr.reshape(-1,3),vi=vi,tree=cKDTree(p.reshape(-1,3)[vi]),allN=n.reshape(-1,3),lo=lo,hw=hw,al=al,aw=aw)
  lines.append('\t'.join([name,k,str(ff)]))
 report[name]={};pairs={}
 for ka,kb in itertools.combinations(want,2):
  va,vb=views[ka],views[kb];src=np.flatnonzero(va['ok']);dist,q=vb['tree'].query(va['xyz'][src]);px=vb['vi'][q];yx=np.stack(np.unravel_index(px,(512,512)),axis=1)
  xy=(yx-vb['lo'])*vb['aw']/vb['hw']+vb['al'];ij=np.floor(xy/8).astype(int).clip(0,63);ii=ij[:,0]*64+ij[:,1]
  good=(dist<.003)&(np.sum(va['n'][src]*vb['allN'][px],axis=1)>.94)&vb['ok'][ii]&(np.linalg.norm(va['c'][src]-vb['c'][ii],axis=1)<.065)&(np.sum(normalized(va['d'][src])*normalized(vb['d'][ii]),axis=1)>.65)
  strong=good.sum();old=set();ids=[];tid=np.flatnonzero(vb['ok']);phase=lambda u:((u//64)%2)*2+(u%2)
  for a,b in zip(src[good],ii[good]):
   if b in old:continue
   old.add(b);ys,xs=tid//64,tid%64;mask=((ys-b//64)**2+(xs-b%64)**2>8**2)&(phase(tid)==phase(b));cc=tid[mask]
   if not len(cc):continue
   ds=np.linalg.norm(vb['c'][cc]-vb['c'][b],axis=1);dd=np.linalg.norm(vb['d'][cc]-vb['d'][b],axis=1)
   ok=(ds<.065)&(dd<.035);cc=cc[ok]
   if not len(cc):continue
   ix=cc[np.argmin((ds+dd)[ok])];ids.append([a,b,ix])
  nm=ka+'_'+kb;pairs[nm]=np.array(ids,dtype='i').reshape(-1,3);report[name][nm]=[int(strong),len(ids)]
 np.savez(o/'pares.npz',**pairs)
(m/'lista.tsv').write_text('\n'.join(lines));(m/'potencia.json').write_text(json.dumps(report,indent=2));print(report)
