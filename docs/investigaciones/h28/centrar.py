from pathlib import Path
import numpy as np,json,os,sys
m,h=map(Path,[os.environ['M28'],os.environ['M18']]);k=sys.argv[1];r=m/k;d=h/k;md=json.loads((d/'procedencia.json').read_text());cap=Path(md['cap']);keys='front left back right top bottom'.split()
gate=np.fromfile(d/'gate.u8','B').reshape(6,64,64);xyz=[];views={}
for i,v in enumerate(keys):
 p=np.fromfile(cap/(v+'-p.f32'),'<f4').reshape(512,512,3);ok=(p<.99999).any(2);y,x=np.where(ok);idx=np.arange(0,len(y),31);A=np.c_[p[y[idx],x[idx]],np.ones(len(idx))];B=np.c_[y[idx],x[idx]];w=np.linalg.lstsq(A,B,rcond=None)[0];err=abs(A@w-B).max();print(v,err,np.quantile(abs(A@w-B),.99));assert np.quantile(abs(A@w-B),.99)<.05 and err<1,(k,v,err);views[v]=w
 for yy,xx in zip(*np.where(gate[i])):
  sl=np.s_[yy*8:yy*8+8,xx*8:xx*8+8];pts=p[sl][ok[sl]]
  if len(pts):xyz.append(np.median(pts,axis=0))
center=np.median(xyz,axis=0);ori={v:(np.clip(np.round(((np.r_[center,1]@w)-128)/8)*8,0,256).astype(int)*2).tolist() for v,w in views.items()}
(r/'ventanas.json').write_text(json.dumps(ori,indent=2));(r/'procedencia.json').write_text(json.dumps(md,indent=2));print(k,center,ori)
