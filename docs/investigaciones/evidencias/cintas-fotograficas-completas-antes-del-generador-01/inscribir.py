from pathlib import Path
import numpy as np,json,os
from scipy.ndimage import distance_transform_edt as edt
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
m,h=map(Path,[os.environ['M22'],os.environ['M18']]);ks='front left back right top bottom'.split()
def run(k):
 d=m/k;d.mkdir(exist_ok=True);p=h/k;md=json.loads((p/'procedencia.json').read_text());cap=Path(md['cap']);views={}
 for v in md['refs']:
  # Read only actual source and Shape maps; own silhouette for photometric lookup, no UV where pigment lives.
  im=np.array(Image.open(cap/(v+'.png')).convert('RGBA').resize((512,512),Image.Resampling.BICUBIC));a=im[:,:,3]>245;pos=np.fromfile(cap/(v+'-p.f32'),'<f4').reshape(-1,3);nn=np.fromfile(cap/(v+'-n.f32'),'<f4').reshape(-1,3)*2-1;nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-8);g=(pos<.99999).any(1).reshape(512,512)
  box=lambda b:np.array([np.where(b)[0].min(),np.where(b)[1].min()]), # use y,x coordinates
  def bounds(b):
   yy,xx=np.where(b);return np.array([yy.min(),xx.min()]),np.array([np.ptp(yy),np.ptp(xx)])
  a0,aw=bounds(a);q0,qw=bounds(g);yx=np.indices((512,512)).transpose(1,2,0);iy,ix=np.rint((yx-q0)*aw/qw+a0).astype(int).clip(0,511).transpose(2,0,1)
  photo=im[iy,ix,:3].astype('f');ch=(photo+3)/(photo+3).sum(2,keepdims=True);ok=(edt(g)>4)&(edt(a)[iy,ix]>4);ids=np.flatnonzero(ok);views[v]=dict(p=pos,n=nn,c=ch.reshape(-1,3),ok=ok,ids=ids,tree=cKDTree(pos[ids]),photo=photo)
 def color(c):
  l,li,center,ri,r=c.transpose(1,0,2);delta1=li-l;delta2=ri-r;mag=lambda x:np.linalg.norm(x,axis=1);a,b=mag(delta1),mag(delta2);span=np.minimum(a,b);yes=(span>.045)&((delta1*delta2).sum(1)>.85*a*b)&(mag(li-ri)<.5*span)&(mag(center-(li+ri)/2)<.5*span)&(mag(l-r)<.5*span);return yes,(delta1+delta2)/2,span
 result={};gallery=Image.new('RGB',(3*200,((len(views)+2)//3)*215),'white');dr=ImageDraw.Draw(gallery)
 for vi,(v,self) in enumerate(views.items()):
  anchors=np.where(self['ok'][::2,::2]);y,x=np.array(anchors)*2;allr=[];orig=[]
  for oy,ox in ((0,1),(1,0),(1,1),(1,-1)):
   for w in (6,10,14,20,28,40):
    span=np.array([-w//2-2,-w//2+2,0,w//2-2,w//2+2]);yy=y[:,None]+span*oy;xx=x[:,None]+span*ox;ok=(yy.min(1)>=0)&(yy.max(1)<512)&(xx.min(1)>=0)&(xx.max(1)<512);I=(yy[ok]*512+xx[ok]);keep=self['ok'].ravel()[I].all(1);I=I[keep]
    a,c,am=color(self['c'][I]);p=self['p'][I];n=self['n'][I];a&=((n[:,:-1]*n[:,1:]).sum(2)>.92).all(1)&(np.linalg.norm(p[:,:-1]-p[:,1:],axis=2)<.012*np.diff(span)[None,:]).all(1);I=I[a];c=c[a];am=am[a]
    if not len(I):continue
    orig.extend(I.tolist())
    for name,q in views.items():
     if name==v:continue
     ds,jj=q['tree'].query(self['p'][I]);J=q['ids'][jj];agree,dv,bm=color(q['c'][J]);agree&=(ds<.003).all(1)&((self['n'][I]*q['n'][J]).sum(2)>.94).all(1)&((dv*c).sum(1)>.85*np.linalg.norm(c,axis=1)*np.linalg.norm(dv,axis=1))
     for i in np.flatnonzero(agree):allr.append([*I[i],ks.index(name),*J[i],np.minimum(am[i],bm[i])])
  rows=np.array(allr).reshape(-1,12);np.save(d/(v+'-cintas.npy'),rows);cells=lambda t:len(np.unique(np.array(np.divmod(np.asarray(t,dtype=int),512)).T//16,axis=0)) if len(t) else 0
  result[v]=dict(candidatos=len(orig),corroborados=len(rows),bloques16=cells(rows[:,2]),bloques_solo_foto=cells(np.array(orig).reshape(-1,5)[:,2]));pic=Image.fromarray(np.uint8(self['photo'])).resize((196,196));pen=ImageDraw.Draw(pic)
  for line in rows:
   p1,p2=(np.array(np.divmod(int(line[i]),512))[::-1]*196/512 for i in (0,4));pen.line([tuple(p1),tuple(p2)],fill=(255,0,180),width=1)
  z=(vi%3*200,vi//3*215);gallery.paste(pic,z);dr.text((z[0],z[1]+196),k+' '+v,fill='black')
 gallery.save(d/'cintas.jpg',quality=96);(d/'inscripcion.json').write_text(json.dumps(result,indent=2));print(k,result,flush=True)
for k in ('orco','robot','traje'):run(k)
