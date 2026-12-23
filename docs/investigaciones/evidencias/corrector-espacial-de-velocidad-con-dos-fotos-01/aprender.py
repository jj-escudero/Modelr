from pathlib import Path
import numpy as np,os,json
o=Path(os.environ['M18']);shape=(6,64,64,4)
def F(x):
 return np.concatenate([x-np.roll(x,s,axis=ax) for ax in (1,2) for s in (-1,1)],axis=3)
def load(k,t):
 d=o/k;get=lambda n:np.fromfile(d/(n+'.f32'),'<f4').reshape(shape)
 a=F(get('x0-'+str(t)));b=F(get('src'));y=get('error-'+str(t));gate=np.fromfile(d/'gate.u8','B').reshape(shape[:3]).astype(bool);return a[gate],b[gate],y[gate]
def adjust(t,src):
 xx=xy=None
 for k in ['centauro','moto']:
  a,b,y=load(k,t);X=np.concatenate([a,b],1) if src else a;X=X.astype('d');x=X.T@X/len(X);v=X.T@y/len(X)
  xx=x if xx is None else xx+x;xy=v if xy is None else xy+v
 return np.linalg.solve(xx+np.eye(len(xx))*.05*np.trace(xx)/len(xx),xy).astype('<f4')
doc={};passed=True
for t in (499,199):
 b0,b1=adjust(t,False),adjust(t,True);b1.tofile(o/f'corrector-{t}.f32');a,b,y=load('tortuga',t);p=np.concatenate([a,b],1)@b1;imp=np.sqrt((b*b).mean(1));rows={}
 for n,g in [('soporte',imp>=0),('detalle',imp>=np.median(imp))]:
  vals=[float(np.sqrt(np.mean((y[g]-z[g])**2))) for z in [np.zeros_like(p),a@b0,p]]
  rows[n]={'n':int(g.sum()),'rmse_nativo_sinFoto_conFoto':vals};passed&=vals[2]<min(vals[:2])
 doc[t]=rows
(o/'transferencia.json').write_text(json.dumps({'pasa':bool(passed),'tortuga_luz_alterna':doc},indent=2));print(passed,doc)
