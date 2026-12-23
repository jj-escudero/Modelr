from pathlib import Path
import numpy as np,os,json,sys
from PIL import Image,ImageDraw
from scipy.ndimage import label,binary_dilation
m=Path(os.environ['M18']);sys.path.insert(0,str(Path.home()/'Workspace/Modelr-estudios/fidelidad/casos/robot-control'));from hombros import materials
keys='front left back right top bottom'.split()
out={};s=Image.new('RGB',(3*200,8*135),'white');dr=ImageDraw.Draw(s);rr=0
for k in ('orco','robot','traje'):
 d=m/k;reg=Path(json.loads((d/'procedencia.json').read_text())['reg']);cells=np.fromfile(d/'gate.u8','B').reshape(6,64,64);res={};out[k]=res
 rois={'orco':[('front',(201,182,305,245),'hebilla'),('right',(196,180,302,251),'perfil'),('left',(208,48,302,135),'colmillo')],'traje':[('right',(213,172,301,240),'franja'),('left',(233,0,321,62),'casco')],'robot':[('front',None,'emblema'),('back',None,'pecho opuesto'),('bottom',None,'suelas')]}[k]
 for v,box,name in rois:
  i=keys.index(v);uv=np.fromfile(reg/(v+'.f32'),'<f4').reshape(512,512,4);ok=uv[:,:,3]>0;im=np.array(Image.open(reg/(v+'-ref.png')).convert('RGB'))
  zone=np.zeros_like(ok)
  if box:
   x,y,xx,yy=box;zone[y:yy,x:xx]=True
  else:
   y,x=np.where(ok);Y,X=np.indices(ok.shape);u=(X-x.min())/np.ptp(x);vv=(Y-y.min())/np.ptp(y)
   zone=(u>.27)&(u<.73)&(vv>.15)&(vv<.55) if v!='bottom' else ((u>.1)&(u<.9)&(vv>.1)&(vv<.9))
   if name=='emblema':
    lab,n=label(zone&ok&(materials(im.astype('f'))==4));mask=lab==(1+np.bincount(lab.ravel())[1:].argmax());zone=binary_dilation(mask,iterations=5)
   y,x=np.where(zone&ok);box=(x.min(),y.min(),x.max()+1,y.max()+1)
  active=cells[i].repeat(8,axis=0).repeat(8,axis=1).astype(bool);zone&=ok
  res[name]={'vista':v,'pixeles_zona':int(zone.sum()),'celdas_que_tocan':int(np.sum(zone.reshape(64,8,64,8).any((1,3))&cells[i].astype(bool))),'cubierta':int((zone&active).sum())}
  for j,ar in enumerate([im,np.where(active[:,:,None],.5*im+.5*np.array([0,255,255]),im),np.where(zone[:,:,None],im,255)]):
   f=Image.fromarray(np.uint8(ar)).crop(tuple(map(int,box)));scale=min(197/f.width,106/f.height);f=f.resize((max(1,round(scale*f.width)),max(1,round(scale*f.height))));s.paste(f,(j*200+(200-f.width)//2,rr*135));dr.text((j*200+2,rr*135+109),k+' '+name+[' / foto',' / filas',' / zona QA'][j],fill='black')
  rr+=1
s.save(m/'cobertura-real.jpg',quality=96);(m/'cobertura-real.json').write_text(json.dumps(out,indent=2));print(out)
