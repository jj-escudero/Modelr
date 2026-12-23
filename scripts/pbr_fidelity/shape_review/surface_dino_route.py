"""Independently verify the six appearance donors from sparse registered evidence."""
import json
import numpy as np
def donors(plan):
 d=json.loads((plan/'plan.json').read_text());order=d['conditioningOrder'];wins=[]
 for g in (32,64):
  n=6*g*g;ids=np.fromfile(plan/f'{g}-indices.i32','<i4').reshape(n,4);w=np.fromfile(plan/f'{g}-weights.f32','<f4').reshape(n,4);c=np.fromfile(plan/f'{g}-confidence.f32','<f4').reshape(n,1)
  if not (np.isfinite(w).all() and np.isfinite(c).all() and (w>=0).all() and ((c>=0)&(c<=1)).all() and (ids>=0).all()):raise ValueError('bad guide evidence')
  ends=np.cumsum([g*g]+[(g//2)**2]*(len(order)-1));who=np.searchsorted(ends,ids,side='right')
  if (who>=len(order)).any():raise ValueError('unknown guide token')
  wc=w/np.maximum(w.sum(1,keepdims=True),np.finfo('f').tiny)*c;mass=np.stack([((who==j)*wc).reshape(6,-1).sum(1) for j in range(len(order))],1)
  v=np.argsort(-mass,axis=1,kind='stable');a,b=v[:,0],v[:,1];m=mass[np.arange(6),a];wins.append(np.where((m>=.01*g*g)&(m>1.5*mass[np.arange(6),b]),a,-1))
 return [order[a if a==b and a>=0 else 0] for a,b in zip(*wins)]
