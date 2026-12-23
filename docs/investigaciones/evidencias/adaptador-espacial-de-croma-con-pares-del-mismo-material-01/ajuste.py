from pathlib import Path
import numpy as np,os,json
o=Path(os.environ['M13']);train=['centauro','moto'];views='left back right top bottom'.split()
def load(k,v,n):return np.fromfile(o/k/(v+'-'+n+'.z32'),'<f4').reshape(64,64,4)
def F(x):
 a=np.pad(x,((1,1),(1,1),(0,0)));return np.concatenate([a[dy:dy+64,dx:dx+64] for dy in range(3) for dx in range(3)],axis=2)
def pairs(k):
 feats=[];ts=[];native=[]
 for v in views:
  src=load(k,v,'foto');t=load(k,v,'objetivo');mask=np.fromfile(o/k/(v+'-mask.u8'),'B').reshape(64,64)>0
  feats.append(F(src)[mask]);ts.append(t[mask]);native.append(src[mask])
 return np.concatenate(feats).astype('d'),np.concatenate(ts).astype('d'),np.concatenate(native).astype('d')
xx=np.zeros((36,36));xy=np.zeros((36,4))
for k in train:
 X,Y,_=pairs(k);xx+=X.T@X/len(X);xy+=X.T@Y/len(X)
coef=np.linalg.solve(xx+np.eye(36)*(.02*np.trace(xx)/36),xy);np.save(o/'conv3x3.npy',coef)
def predict(X):
 z=X@coef;room=np.linalg.norm(X.reshape(-1,9,4),axis=2).max(1);return z*np.minimum(1,room/np.maximum(np.linalg.norm(z,axis=1),1e-10))[:,None]
doc={};X,Y,raw=pairs('tortuga');Z=predict(X)
for n,sel in [('todos',np.ones(len(X),bool)),('detalle',np.linalg.norm(Y,axis=1)>=np.quantile(np.linalg.norm(Y,axis=1),.75))]:
 doc[n]={'celdas':int(sel.sum()),'rmse':[float(np.sqrt(np.mean((Y[sel]-v[sel])**2))) for v in (np.zeros_like(Y),raw,Z)]}
passed=all(d['rmse'][2]<min(d['rmse'][:2]) for d in doc.values());(o/'transferencia.json').write_text(json.dumps({'tortuga-luz-alterna':doc,'pasa':passed},indent=2));print(passed,doc)
if passed:
 for v in ['front']+views:
  src=load('traje',v,'foto');z=predict(F(src).reshape(-1,36)).reshape(64,64,4);assert v!='front' or np.max(abs(z))==0
  z.astype('<f4').tofile(o/'traje'/(v+'-pred.f32'))
