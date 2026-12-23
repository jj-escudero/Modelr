from pathlib import Path
import numpy as np,json,hashlib,sys,os
from scipy.ndimage import distance_transform_edt as edt,map_coordinates
from scipy.spatial import cKDTree
from PIL import Image
o,z=map(Path,[os.environ['M18'],os.environ['Z']]);sys.path.insert(0,str(Path.home()/'Workspace/Modelr-fork/scripts/pbr_fidelity/shape_review'));from physical_gate.measure import scene,srgb
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
dirs=['centauro-desde-inicio-nativo-01/paint','moto-perfil-checkpoint-01/paint','tortuga-desde-inicio-nativo-01/paint','orco','robot-revisor-semantico-01/paint','traje-seis-desde-shape-factorial-01/g4-s1714655987/paint']
names='centauro moto tortuga orco robot traje'.split();keys='front left back right top bottom'.split()
def generate(name):
 i=names.index(name);j=z/dirs[i];d=Path(os.environ['M19'])/name;d.mkdir(exist_ok=True);cap=j/'initial-conditioning' if i in (0,2,5) else (o/'geometria/moto' if i==1 else Path(os.environ['T'])/name);r=j/'iterative-decoder-review/round-01/revision-ia-regional';reg=[r/'calibracion/camaras-512']*3+[z/'orco-ia-desde-padre-01/revision-ia-regional/calibracion/camaras-512',r.parent/'decoder-cameras-512',z/'traje-seis-desde-shape-factorial-01/camaras-de-soporte'];reg=reg[i];md=json.loads((reg/'registration.json').read_text());req=json.loads((j/'request.json').read_text());assert md['meshSHA256']==sha(j/'parent/mesh.tmesh');train=i<3
 rec=json.loads(next(p for p in (cap/'native-start.json',cap/'inicio-recalculado.json') if p.exists()).read_text())
 assert all(sha(cap/k)==v for k,v in rec['files'].items())
 meta={'j':str(j),'cap':str(cap),'reg':str(reg),'refs':list(req['references']),'teacher':train};assert not train; (d/'procedencia.json').write_text(json.dumps(meta,indent=2));ctx={}
 if train:mr=np.asarray(Image.open(j/'parent/mr.png').convert('RGB')).astype('f')
 for k in keys:
  present=k in req['references'];uv=np.fromfile(reg/(k+'.f32'),'<f4').reshape(512,512,4);pos=np.fromfile(cap/(k+'-p.f32'),'<f4').reshape(512,512,3);geo=(pos<.99999).any(2);assert np.array_equal(geo,uv[:,:,3]>0)
  nn=np.fromfile(cap/(k+'-n.f32'),'<f4').reshape(512,512,3)*2-1;nn/=np.maximum(np.linalg.norm(nn,axis=2,keepdims=True),1e-8)
  if train:
   ar=scene(r/('padre-alterna' if i==2 else 'padre-nativa'),k);ok=geo&(ar[:,:,3]>.995);ph=srgb(ar[:,:,:3]).astype('f')
   al=np.array(Image.open(reg/(k+'-albedo.png')).convert('RGB'));al[~geo]=255;Image.fromarray(al).save(d/(k+'-al.png'));yx=np.stack([uv[:,:,1]*mr.shape[0]-.5,uv[:,:,0]*mr.shape[1]-.5]);a=np.stack([map_coordinates(c,yx,order=1,mode='nearest') for c in mr.transpose(2,0,1)],2);a[~geo]=255;Image.fromarray(a.round().astype('B')).save(d/(k+'-mr.png'))
  elif present:
   ok=geo&(np.array(Image.open(reg/(k+'-mask.png')).convert('L'))>245);ph=np.array(Image.open(reg/(k+'-ref.png')).convert('RGB')).astype('f')
  if not present:continue
  assert md['guideSHA256'][k]==sha(cap/(k+'.png'))
  ph[~ok]=255;Image.fromarray(ph.round().astype('B')).save(d/(k+'-fuente.png'))
  safe=edt(ok)>5;px=np.flatnonzero(safe);c=(ph+3)/(ph+3).sum(2,keepdims=True);ctx[k]=(px,cKDTree(pos.reshape(-1,3)[px]),pos.reshape(-1,3),nn.reshape(-1,3),c.reshape(-1,3),safe)
 gate=np.zeros((6,64,64),bool);evidence={}
 for v,k in enumerate(keys):
  if k not in ctx or k=='front':continue
  px,_,p,n,c,safe=ctx[k];pix=np.zeros(512*512,bool);segments={};negatives=set()
  for off in (4,4*512):
   b=px+off;good=safe.ravel()[b]&(np.sum(n[px]*n[b],1)>.94)&(np.linalg.norm(p[px]-p[b],axis=1)<.025)
   diff=c[b]-c[px];mag=np.linalg.norm(diff,axis=1);good&=((mag>.045)|(mag<.015))
   a,b,du,mag=px[good],b[good],diff[good],mag[good]
   if not len(a):continue
   for k2,(ids,tree,pp,nn,cc,_) in ctx.items():
    if k==k2:continue
    ds,ii=tree.query(p[a]);dt,jj=tree.query(p[b]);s,t=ids[ii],ids[jj];dv=cc[t]-cc[s];m=np.linalg.norm(dv,axis=1)
    same=(ds<.003)&(dt<.003)&((n[a]*nn[s]).sum(1)>.94)&((n[b]*nn[t]).sum(1)>.94)
    ng=same&(mag<.015)&(m<.015);negatives.update(zip(a[ng],b[ng]));agree=same&(mag>.045)&(m>.045)&((du*dv).sum(1)>.85*m*mag)
    for aa,bb,axis,mag_ in zip(a[agree],b[agree],du[agree]/mag[agree,None],np.minimum(mag[agree],m[agree])):
     pair=(int(aa),int(bb));vec=axis*.5*mag_
     if pair not in segments or np.linalg.norm(vec)<np.linalg.norm(segments[pair]):segments[pair]=vec
    pix[a[agree]]=True;pix[b[agree]]=True
  mat=pix.reshape(64,8,64,8).sum((1,3));gate[v]=mat>=4
  mask=gate[v].repeat(8,0).repeat(8,1).ravel()
  sel={pair:vec for pair,vec in segments.items() if mask[pair[0]] and mask[pair[1]]}
  neg=sorted(pair for pair in negatives if mask[pair[0]] and mask[pair[1]]);np.array(neg,'<i4').reshape(-1,2).tofile(d/(k+'-neutros.i32'))
  assert len(sel)>0;np.array(list(sel),'<i4').tofile(d/(k+'-pares.i32'));np.array(list(sel.values()),'<f4').tofile(d/(k+'-sentido.f32'))
  evidence[k]={'pixels':int(pix.sum()),'cells':int(gate[v].sum())}
 gate.astype('B').tofile(d/'gate.u8');(d/'soporte.json').write_text(json.dumps(evidence,indent=2));print(name,evidence,flush=True)
if __name__=='__main__':
 for name in sys.argv[1:] or names:generate(name)
