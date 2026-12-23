from fuente import *
from scipy.ndimage import map_coordinates
from PIL import ImageDraw
ph,ga=map(Path,[os.environ['PH'],os.environ['GA']]);ctx={};exec((Path(os.environ['M10'])/'estudio.py').read_text().split('def case(name)')[0],ctx);pr,d0,glb=ctx['pr'],ctx['d'],ctx['glb'];lum=np.array([.2126,.7152,.0722]);ch=lambda x:(x+3)/(x+3).sum(2,keepdims=True)
def near(im,obs):
 L=lin(im/255);yl=(L@lum)[:,:,None];c=L/np.maximum(L.sum(2,keepdims=True),1e-10);u=obs[:,:,:3];r=obs[:,:,3:4];weight=obs[:,:,4:5]
 delta=u-c;length=np.linalg.norm(delta,axis=2,keepdims=True);q=c+weight*delta*np.maximum(0,1-r/np.maximum(length,1e-8));target=yl*q/np.maximum((q@lum)[:,:,None],1e-10)
 diff=target-L;step=np.minimum(1,np.min(np.where(diff>1e-8,(1-L)/np.maximum(diff,1e-8),np.where(diff< -1e-8,-L/np.minimum(diff,-1e-8),1)),axis=2,keepdims=True));new=L+step*diff
 assert np.max(abs((new@lum)-(L@lum)))<2e-6
 return np.where(weight>0,255*np.where(new<=.0031308,12.92*new,1.055*np.maximum(new,0)**(1/2.4)-.055),im)
report={};sheet=Image.new('RGB',(4*178,6*121),'white');dr=ImageDraw.Draw(sheet)
for row,k in enumerate(('orco','robot','traje')):
 d=m/k;md=json.loads((h/k/'procedencia.json').read_text());j=Path(md['j']);reg=Path(md['reg']);best=next(n for n in pr if ctx['cases'][k][1] in n);geom,tex,sha=glb(d0/best);tex*=255;parent=glb(j/'parent/checkpoint.glb')[0];assert sha==pr[best] and all(geom[k]==parent[k] for k in ('POSITION','INDEX','TEXCOORD_0'))
 native=np.array(Image.open(j/'decoder-color.png').convert('RGB')).astype('f');imgs={};cols={}
 for v in md['refs']:
  i=keys.index(v);uv=np.fromfile(reg/(v+'.f32'),'<f4').reshape(512,512,4);co=np.stack([uv[:,:,1]*tex.shape[0]-.5,uv[:,:,0]*tex.shape[1]-.5]);al=np.stack([map_coordinates(c,co,order=1,mode='nearest') for c in tex.transpose(2,0,1)],2);al[uv[:,:,3]<=0]=255;src=np.array(Image.open(reg/(v+'-ref.png')).convert('RGB')).astype('f');im=native[:,i*512:(i+1)*512];pred=near(im,np.fromfile(d/(v+'-observacion.f32'),'<f4').reshape(512,512,5));imgs[v]=[src,al,im,pred];cols[v]=[ch(a).reshape(-1,3) for a in imgs[v]]
 rows={}
 masks={v:np.fromfile(d/(v+'-observacion.f32'),'<f4').reshape(-1,5)[:,4] for v in md['refs']}
 allcounts={key:0 for key in ['nuevas_lecturas_falsas','salen_de_lecturas_falsas','solo_un_extremo','dos_extremos','ya_habia_falso_en_aprobado','nueva_ambas_corregidas_sin_taper','lecturas_no_marca','lecturas_con_ambos_pesos_uno','nuevas_con_ambos_a_mitad','neutro_era_oscuro','solo_uno_recibe_cambio_real']}
 for pair,R in np.load(ph/k/'bordes-qa.npz').items():
  a,b=pair.split('_');f,t,s,z,label=R[R[:,4]==0].T
  for v,l,r in [(a,f,t),(b,s,z)]:
   ds=[im[r]-im[l] for im in cols[v]];gt=ds[0];bad=np.stack([np.linalg.norm(v,axis=1)>.045 for v in ds[1:]])
   new=~bad[1]&bad[2];fix=bad[1]&~bad[2];q1=masks[v][l];q2=masks[v][r];f1=q1>0;f2=q2>0;al=imgs[v][2].reshape(-1,3)
   ch0=cols[v][2];ch1=cols[v][3];s1=(np.linalg.norm(ch0[l]-ch1[l],axis=1)>.001);s2=(np.linalg.norm(ch0[r]-ch1[r],axis=1)>.001)
   for key,pred in [('nuevas_lecturas_falsas',new),('lecturas_no_marca',new|~new),('lecturas_con_ambos_pesos_uno',(q1==1)&(q2==1)),('nuevas_con_ambos_a_mitad',new&(q1==.5)&(q2==.5)),('salen_de_lecturas_falsas',fix),('solo_un_extremo',new&(f1^f2)),('dos_extremos',new&f1&f2),('ya_habia_falso_en_aprobado',new&bad[0]),('nueva_ambas_corregidas_sin_taper',new&(q1==1)&(q2==1)),('neutro_era_oscuro',new&(al[l].mean(1)<50)&(al[r].mean(1)<50)),('solo_uno_recibe_cambio_real',new&(s1^s2))]:allcounts[key]+=int(pred.sum())
 report[k]=allcounts
print(report);(m/'atribucion-falsos.json').write_text(json.dumps(report,indent=2))
