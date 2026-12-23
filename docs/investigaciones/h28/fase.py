# Measure where a color transition occurs, along the authenticated source segment.
from pathlib import Path
import numpy as np,sys,os,json
from scipy.ndimage import map_coordinates
s=(Path(os.environ['M28'])/'cotejar.py').read_text();exec(s[:s.index('metrics={}')]);assert views
def phase(v,f,t):
 xy=np.stack(np.divmod(f,512),axis=1);du=np.stack(np.divmod(t,512),axis=1)-xy;length=np.linalg.norm(du,axis=1);u=du/np.maximum(length,1e-8)[:,None];offset=np.arange(-10,10.01,.5);pos=xy[:,None,:]+.5*du[:,None,:]+u[:,None,:]*offset[None,:,None];grid=pos.transpose(2,0,1);photo=views[v][0];d=photo[t]-photo[f];amp=np.linalg.norm(d,axis=1);direction=d/np.maximum(amp,1e-9)[:,None];profs=[]
 for im in views[v]:
  values=sample(im.reshape(512,512,3),grid);profs.append((values*direction[:,None,:]).sum(2))
 # Matched 2px derivative; require a unique identifiable peak on the source, inside the actual 8px feature. Never reject a candidate for having no peak before denominators are formed.
 deriv=np.stack(profs)[:,:,4:]-np.stack(profs)[:,:,:-4]
 tpos=offset[2:-2];inds=deriv.argmax(-1);peak=np.take_along_axis(deriv,inds[:,:,None],axis=-1)[:,:,0];loc=tpos[inds];second=np.where(abs(tpos[None,:]-loc[0,:,None])>3,deriv[0],-np.inf).max(1)
 mask=map_coordinates(support[v].reshape(512,512).astype('B'),grid,order=0,mode='constant',cval=0).all(1);valid=mask&(peak[0]>.025)&(second<.75*peak[0])&(abs(loc[0])<=.5*length)
 return valid,abs(loc-loc[0]),peak>.5*peak[0]
rows=[];details={}
for pair,ar in np.load(ph/k/'bordes-qa.npz').items():
 a,b=pair.split('_');f,t,s,z=ar[ar[:,4]==1,:4].T
 if not len(f):continue
 va,pa,ha=phase(a,f,t);vb,pb,hb=phase(b,s,z);both=va&vb
 score=(pa<=2)&(pb<=2)&ha&hb
 details[pair]=[int(both.sum()),*map(int,score[1:,both].sum(1))];rows.append(details[pair])
tot=np.array(rows).sum(0).tolist();print('localizacion +/- 2 px con contraste en dos fotos. n mejor nativo ventana',tot)
(r/'fase.json').write_text(json.dumps({'columnas':['n','mejor','nativo','ventana'],'total':tot,'por_par':details},indent=2))
