from pathlib import Path
import numpy as np,json,os
from PIL import Image
h,m=(Path(os.environ[k]) for k in ('M11','M14'));d=m/'traje';ctx={};exec((h/'pesos.py').read_text().split('meta={}')[0],ctx);views=ctx['views'];cap=ctx['cap'];keys=ctx['keys'];meta={}
def link(f):
 src=h/'traje'/f;dst=d/f
 if dst.is_symlink():assert dst.resolve()==src.resolve()
 else:dst.symlink_to(src)
for g in [32,64]:
 for f in [f'{g}-rows.i32',f'{g}-pesos.f32']:link(f)
 rows=np.fromfile(d/f'{g}-rows.i32','<i4');weights=np.fromfile(d/f'{g}-pesos.f32','<f4').reshape(-1,4);clr=np.zeros((len(rows),2,3),'f')
 for i,r in enumerate(rows):
  v=r//(g*g);y,x=divmod(r%(g*g),g);u=(y*512//g+256//g)*512+(x*512//g+256//g);clr[i,0]=views[v][2][u];other=next(int(k) for k in np.flatnonzero(weights[i]) if k!=v);p,n,c,ok,px,tree=views[other];dist,k=tree.query(views[v][0][u]);assert dist<.003;clr[i,1]=c[px[k]]
 for j,key in enumerate(keys):
  ph=np.asarray(Image.open(cap/(key+'.png')).convert('RGBA').resize((512,512),Image.Resampling.BICUBIC));a=ph[:,:,3]>=245;c=ph[:,:,:3].astype('f')+3;c/=c.sum(2,keepdims=True)
  gg=g if j==0 else g//2;step=512//gg;yy,xx=np.mgrid[:gg,:gg]*step+step//2;ofs=np.floor(np.linspace(-.44,.44,5)*step).astype(int);taps=np.stack([c[yy+dy,xx+dx].reshape(-1,3) for dy in ofs for dx in ofs],axis=1);alpha=np.stack([a[yy+dy,xx+dx].ravel() for dy in ofs for dx in ofs],axis=1)
  mask=np.zeros((len(rows),gg*gg),'B')
  for i in np.flatnonzero(weights[:,j]):
   wrong=alpha&(np.linalg.norm(taps-clr[i,0],axis=2)>.12)&(np.linalg.norm(taps-clr[i,1],axis=2)>.12);mask[i]=(wrong.mean(1)>=.90)
  assert (mask.sum(1)<mask.shape[1]).all();mask.tofile(d/f'{g}-{j}-veto.u8');meta[f'{g}-{key}']={'paresFilaClave':int(mask.sum()),'filasConVeto':int((mask.sum(1)>0).sum())}
(d/'veto.json').write_text(json.dumps(meta,indent=2));print(meta)
for f in ['control-color.png','control-mr.png','emisores-y-receptores-qa.npz','inscripcion-qa.json']:link(f)
s=(h/'ensayo.swift').read_text().replace('weights:MLXArray}', 'weights:MLXArray, veto:[MLXArray]}')
p='a[6*g*g]=Obs(rows:MLXArray(r),weights:MLXArray(w,[r.count,4]))'
s=s.replace(p,r'''let masks=try (0..<4).map{j in let n=j==0 ? g*g:g*g/4;let b=try Data(contentsOf:root.appendingPathComponent("\(g)-\(j)-veto.u8"));precondition(b.count==r.count*n);return MLXArray(Array(b)).reshaped([1,1,r.count,n])};a[6*g*g]=Obs(rows:MLXArray(r),weights:MLXArray(w,[r.count,4]),veto:masks)''')
p='let piece=SoftPBR.sdpaFlat(qq,k[0...,sl,0...],vv[0...,sl,0...],heads:heads,scale:scale)'
assert s.count(p)==1
# Keep the original MLX fast SDPA and add the exact softmax delta, so rows without veto have zero intervention.
s=s.replace(p,p.replace('let piece','let original')+'''
 let count=sl.count
 let logits=matmul(qq.reshaped([1,nr,heads,hd]).transposed(0,2,1,3),k[0...,sl,0...].reshaped([1,count,heads,hd]).transposed(0,2,3,1)).asType(.float32)*scale
 let mask=plan.veto[j].asType(.float32),base=softmax(logits,axis:-1),plus=softmax(logits-mask*Float(1e4),axis:-1)
 let value=vv[0...,sl,0...].reshaped([1,count,heads,hd]).transposed(0,2,1,3)
 let correction=matmul((plus-base).asType(value.dtype),value).transposed(0,2,1,3).reshaped([1,nr,heads*hd])
 let piece=original+correction.asType(original.dtype)
 if !logged.contains(l) {let ww=plan.weights[0...,j].reshaped([1,1,nr]);print("masa-vetada",l,j,(sum(sum(base*mask,axis:-1)*ww)/(sum(ww)*Float(heads)+1e-8)).item(Float.self));fflush(stdout)}
''').replace('"por-foto"','"veto"');(m/'ensayo.swift').write_text(s)
for f in ['qa.py','anchura.py','axiales.py','cotejo_dos_fotos.py','localizar_veto.py']:
 y=(h/f).read_text().replace("os.environ['M11']","os.environ['M14']").replace("'por-foto'","'veto'").replace('H11 por foto','H14 veto').replace("'H11'","'H14'").replace('correctas_ambas_h11','correctas_ambas_h14');(m/f).write_text(y)
