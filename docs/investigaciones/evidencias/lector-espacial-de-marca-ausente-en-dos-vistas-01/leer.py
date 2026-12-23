from mapa import *
train=('centauro','moto','tortuga');test=('orco','robot','traje')
def patches(k,v,q):
 d=m/k;z=np.fromfile(d/(v+'-bloque.f32'),'<f4').reshape(64,64,320)
 if q==4:z=z.reshape(32,2,32,2,320).mean((1,3))
 return z
def cells(k,v,f,q):
 d=m/k;im=np.array(Image.open(d/(v+'-sensor.png')).convert('RGB')).astype('f');raw=ch(im);w=q*4;g=512//w;al=np.array(Image.open(f).convert('RGBA').getchannel('A').resize((512,512),Image.Resampling.BICUBIC))>245
 ok=al.reshape(g,w,g,w).mean((1,3))>.97
 col=raw.reshape(g,q,4,g,q,4,3).mean((2,5)).transpose(0,2,1,3,4)
 return col,ok
def fit(q):
 xs=[];ys=[];ww=[]
 for k in train:
  X=[];Y=[]
  for n,v,f,*_ in lines:
   if n!=k or v=='front':continue
   y,ok=cells(k,v,f,q);X.append(patches(k,v,q)[ok]);Y.append(y[ok].reshape(-1,q*q*3))
  x=np.concatenate(X);xs.append(x);ys.append(np.concatenate(Y));ww.append(np.full(len(x),1/(len(train)*len(x))))
 x,y,w=np.concatenate(xs).astype('d'),np.concatenate(ys).astype('d'),np.concatenate(ww);xm=w@x;ym=w@y;std=np.sqrt(w@((x-xm)**2)).clip(.0001);X=(x-xm)/std;z=X.T@(w[:,None]*X);coef=np.linalg.solve(z+np.eye(len(z))*(.015*np.trace(z)/len(z)),X.T@(w[:,None]*(y-ym)))
 np.savez(m/f'lector-{q}.npz',coef=coef,xm=xm,ym=ym,std=std,examples=len(x))
def predict(k,v,q):
 p=np.load(m/f'lector-{q}.npz');x=patches(k,v,q);g=x.shape[0];y=((x-p['xm'])/p['std'])@p['coef']+p['ym'];y=y.reshape(g,g,q,q,3)
 result={}
 for n,vals in [('situada',y),('media',np.broadcast_to(y.mean((2,3),keepdims=True),y.shape)),('descolocada',np.roll(y,(q//2,q//2),(2,3)))]:
  result[n]=vals.transpose(0,2,1,3,4).reshape(128,128,3).astype('f')
 return result
def score(k):
 d=m/k;md=json.loads((h/k/'procedencia.json').read_text());reg=Path(md['reg']);en=np.load(m/(k+'-inscripcion-qa.npz'));arms={};ref={};qa={}
 for v in md['refs']:
  mp=np.fromfile(d/(v+'-coords-qa.f32'),'<f4').reshape(512,512,2);ref[v]=ch(np.asarray(Image.open(reg/(v+'-ref.png')).convert('RGB')).astype('f')).reshape(-1,3)
  for q in (2,4):
   out=predict(k,v,2 if v=='front' else q)
   for n,y in out.items():
    label=str(q)+'_'+n
    if v=='front':y=out['situada'] # isolate the auxiliaries; front is the same in all comparisons
    arms.setdefault(label,{})[v]=sample(y,(mp+.5)/4-.5)
 report={}
 for cls in ('perdidas','conservadas','ausencia'):
  r={key:0 for key in arms};r['n']=0
  for key in en.files:
   a,b,c=key.split('_')
   if c!=cls:continue
   f,t,s,z=en[key].T;r['n']+=len(f)
   for arm,view in arms.items():
    ok=[]
    for v,l,j in [(a,f,t),(b,s,z)]:
     gt=ref[v][j]-ref[v][l];dlt=view[v][j]-view[v][l];ok.append(np.linalg.norm(dlt,axis=1)>.045 if c=='ausencia' else np.sum(gt*dlt,axis=1)>.5*np.sum(gt*gt,axis=1))
    r[arm]+=int(((ok[0]|ok[1]) if cls=='ausencia' else (ok[0]&ok[1])).sum())
  report[cls]=r
 (d/'lectura.json').write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
 import sys
 if 'fit' in sys.argv:
  for q in (2,4):fit(q)
 if 'score' in sys.argv:
  for k in test:print(k,score(k))
