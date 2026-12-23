from pathlib import Path
import numpy as np,os,json
o,h=(Path(os.environ[k]) for k in ('M20','M18'));dims=(6,64,64,4)
def read(d,f):return np.fromfile(d/f,'<f4').reshape(dims).astype('d')
def meta(k):return np.fromfile(h/k/'gate.u8','B').reshape(dims[:3])>0
result={};passed=True
for t in (499,199):
 xy=xx=0
 for k in ['centauro','moto']:
  sel=meta(k);a=read(o/k,f'situada-{t}.f32')[sel];y=read(h/k,f'error-{t}.f32')[sel];xy+=np.mean(a*y);xx+=np.mean(a*a)
 gain=xy/xx;assert np.isfinite(gain);k='tortuga';d=o/k;gate=meta(k);e=read(h/k,f'error-{t}.f32');pred=[0*e]+[read(d,f'{n}-{t}.f32')*gain for n in ('situada','descolocada')]
 src=read(h/k,'src.f32');amp=np.linalg.norm(src-sum(np.roll(src,s,axis=ax) for ax in (1,2) for s in (-1,1))/4,axis=3);comp={}
 for n,sel in [('soporte',gate),('detalle',gate&(amp>=np.median(amp[gate]))),('fuera',~gate)]:
  scores=[np.sqrt(np.mean((e[sel]-q[sel])**2)) for q in pred];comp[n]=dict(n=int(sel.sum()),rmse_nativo_fuente_barajada=scores)
  passed&=(scores[1]<=scores[0] if n=='fuera' else scores[1]<min(scores[0],scores[2]))
 result[t]=dict(ganancia=gain,metrica=comp)
(o/'decision.json').write_text(json.dumps({'pasa':bool(passed),'tortuga':result},indent=2));print(passed,result)
