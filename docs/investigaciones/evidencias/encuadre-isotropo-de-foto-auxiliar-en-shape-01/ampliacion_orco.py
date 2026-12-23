from pathlib import Path
import numpy as np,json,os
from PIL import Image,ImageDraw
m=Path(os.environ['M21']);d=m/'orco';meta=json.loads((d/'procedencia.json').read_text());reg=Path(meta['reg']);ctx={};exec((m/'qa_orco.py').read_text().split("keys='front")[0],ctx);from scipy.ndimage import map_coordinates
atlas=ctx['t'];keys='front left back right top bottom'.split();gate=np.fromfile(d/'gate.u8','B').reshape(6,64,64);res={};sh=Image.new('RGB',(5*215,3*155),'white');dr=ImageDraw.Draw(sh);ar=[np.array(Image.open(d/(s+'-color.png')).convert('RGB')).astype('f') for s in ('control','espacial')];norm=lambda v:(v+3)/(v+3).sum(2,keepdims=True)
for y,(k,box,name) in enumerate([('right',(196,180,302,251),'cinturon'),('left',(208,48,302,135),'colmillo'),('front',(201,182,305,245),'hebilla')]):
 i=keys.index(k);sl=np.s_[:,512*i:512*(i+1)];ctrl,cand=[t[sl] for t in ar];ph=np.array(Image.open(reg/(k+'-ref.png')).convert('RGB')).astype('f');uv=np.fromfile(reg/(k+'.f32'),'<f4').reshape(512,512,4);ok=uv[:,:,3]>0;coords=np.stack([uv[:,:,1]*atlas.shape[0]-.5,uv[:,:,0]*atlas.shape[1]-.5]);al=np.stack([map_coordinates(c,coords,order=1,mode='nearest') for c in atlas.transpose(2,0,1)],2);al[~ok]=255
 a=gate[i].repeat(8,0).repeat(8,1).astype(bool);l,t,r,b=box;region=np.zeros((512,512),bool);region[t:b,l:r]=True;region&=ok
 dz=abs(ctrl-cand).mean(2);er=[np.linalg.norm(norm(im)-norm(ph),axis=2) for im in [al,ctrl,cand]]
 res[k]={}
 for tag,area in [('rectangulo',region),('celdas_con_contraste_fotografico_H18',region&a)]:
  if area.any():res[k][tag]={'n':int(area.sum()),'deltaRGB_p50_95_99':np.percentile(dz[area],[50,95,99]).round(2).tolist(),'error_de_croma_aprobado_nativo_tratado':[round(float(e[area].mean()),5) for e in er]}
 for x,(im,n) in enumerate(zip([ph,al,ctrl,cand,np.clip(128+(cand-ctrl)*4,0,255)],['foto','aprobado','nativo','con fuente','delta RGB x4'])):
  f=Image.fromarray(np.uint8(im)).crop(box);f.thumbnail((210,125));f=f.resize((round(f.width*min(210/f.width,125/f.height)),round(f.height*min(210/f.width,125/f.height))));sh.paste(f,(215*x+(215-f.width)//2,155*y));dr.text((215*x+4,155*y+128),name+' / '+n,fill='black')
sh.save(d/'borde-real.jpg',quality=97);(d/'borde-real.json').write_text(json.dumps(res,indent=2))
