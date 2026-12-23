import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(os.environ['M23'])))
from fuente import *
from relativa import near_rel
outdir=Path(os.environ['M24'])

from scipy.ndimage import map_coordinates
from PIL import ImageDraw
ph,ga=map(Path,[os.environ['PH'],os.environ['GA']]);ctx={};exec((Path(os.environ['M10'])/'estudio.py').read_text().split('def case(name)')[0],ctx);pr,d0,glb=ctx['pr'],ctx['d'],ctx['glb'];lum=np.array([.2126,.7152,.0722]);ch=lambda x:(x+3)/(x+3).sum(2,keepdims=True)
def near(im,obs):
 L=lin(im/255);yl=(L@lum)[:,:,None];c=L/np.maximum(L.sum(2,keepdims=True),1e-10);u=obs[:,:,:3];r=obs[:,:,3:4];weight=obs[:,:,4:5]
 delta=u-c;length=np.linalg.norm(delta,axis=2,keepdims=True);q=c+weight*delta*np.maximum(0,1-r/np.maximum(length,1e-8));target=yl*q/np.maximum((q@lum)[:,:,None],1e-10)
 diff=target-L;step=np.minimum(1,np.min(np.where(diff>1e-8,(1-L)/np.maximum(diff,1e-8),np.where(diff< -1e-8,-L/np.minimum(diff,-1e-8),1)),axis=2,keepdims=True));new=L+step*diff
 assert np.max(abs((new@lum)-(L@lum)))<2e-6
 return np.where(weight>0,255*np.where(new<=.0031308,12.92*new,1.055*np.maximum(new,0)**(1/2.4)-.055),im)
report={};sheet=Image.new('RGB',(4*178,6*121),'white');dr=ImageDraw.Draw(sheet)
for row,k in enumerate(('orco','robot','traje')):
 d=m/k;md=json.loads((h/k/'procedencia.json').read_text());j=Path(md['j']);reg=Path(md['reg']);best=next(n for n in pr if ctx['cases'][k][1] in n);geom,tex,sha=glb(d0/best);tex*=255;parent=glb(j/'parent/checkpoint.glb')[0];assert sha==pr[best] and all(geom[k]==parent[k] for k in ('POSITION','INDEX','TEXCOORD_0'))
 native=np.array(Image.open(j/'decoder-color.png').convert('RGB')).astype('f');imgs={};cols={}
 for v in md['refs']:
  i=keys.index(v);uv=np.fromfile(reg/(v+'.f32'),'<f4').reshape(512,512,4);co=np.stack([uv[:,:,1]*tex.shape[0]-.5,uv[:,:,0]*tex.shape[1]-.5]);al=np.stack([map_coordinates(c,co,order=1,mode='nearest') for c in tex.transpose(2,0,1)],2);al[uv[:,:,3]<=0]=255;src=np.array(Image.open(reg/(v+'-ref.png')).convert('RGB')).astype('f');im=native[:,i*512:(i+1)*512];pred=near_rel(im,np.fromfile(d/(v+'-observacion.f32'),'<f4').reshape(512,512,5),k,v);imgs[v]=[src,al,im,pred];cols[v]=[ch(a).reshape(-1,3) for a in imgs[v]]
 rows={}
 for pair,R in np.load(ph/k/'bordes-qa.npz').items():
  a,b=pair.split('_');f,t,s,z,label=R.T;hits=[];bad=[]
  for v,l,r in [(a,f,t),(b,s,z)]:
   ds=[im[r]-im[l] for im in cols[v]];gt=ds[0];amp=np.linalg.norm(gt,axis=1);hits.append(np.stack([(gt*v).sum(1)>.5*amp**2 for v in ds[1:]]));bad.append(np.stack([np.linalg.norm(v,axis=1)>.045 for v in ds[1:]]))
  rows[pair]={'n':np.bincount(label,minlength=2).tolist(),'bien_en_dos':(hits[0]&hits[1])[:,label==1].sum(1).tolist(),'falso_en_una':(bad[0]|bad[1])[:,label==0].sum(1).tolist()}
 sums={q:np.sum([r[q] for r in rows.values()],axis=0).tolist() for q in next(iter(rows.values()))};g0,g1,g2=sums['bien_en_dos'];b0,b1,b2=sums['falso_en_una'];report[k]={'totales':sums,'pasa':g2>max(g0,g1) and b2<=min(b0,b1),'pares':rows}
 for ii,(n,v,r) in enumerate(json.loads((ga/(k+'.json')).read_text())['muestras_qa'][:2]):
  y,x=np.divmod(r[0],512);box=x-38,y-24,x+38,y+24
  for c,ar in enumerate(imgs[v]):
   f=Image.fromarray(np.uint8(np.clip(ar,0,255))).crop(box).resize((174,96));sheet.paste(f,(178*c,(row*2+ii)*121));dr.text((178*c+2,(row*2+ii)*121+97),k+' '+v+' / '+['foto','aprobado','nativo','cota fuente'][c],fill='black')
sheet.save(outdir/'alcance-no-es-paint.jpg',quality=96);(outdir/'decision.json').write_text(json.dumps(report,indent=2));print({k:(r['totales'],r['pasa']) for k,r in report.items()})
