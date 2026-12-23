from cotejo_dos_fotos import *
from PIL import ImageDraw
from scipy.ndimage import uniform_filter,binary_dilation
data=np.load(d/'emisores-y-receptores-qa.npz');pics=[rgb(d/(a+'-color.png')) for a in ('control','contradiccion')];sheet=Image.new('RGB',(960,408),'#eee');dr=ImageDraw.Draw(sheet);summary={}
for row,(a,b) in enumerate([(1,2),(1,4),(2,3)]):
 name=keys[a]+'_'+keys[b];ii=data[name];pos=data[name+'_label'];out={};gr={}
 for i in [a,b]:
  xy=coords(i,ii);ar=[p[:,i*512:(i+1)*512] for p in pics];ss=[score(sample(im,xy)) for im in ar];bad=(~pos)&(ss[0]<=0)&(ss[1]>0);near=np.unique(np.rint(xy[bad]).astype(int),axis=0);m=np.zeros((512,512),bool);m[near[:,0],near[:,1]]=True;diff=abs(ar[1]-ar[0])[m];out[keys[i]]={'UV':int(bad.sum()),'screenPixels':len(near),'deltaRGBp50_p95':np.percentile(diff.mean(1),[50,95]).tolist() if len(near) else []}
  if len(near):gr[i]=(len(near),m,ar)
 if not gr:
  summary[name]=out;continue
 i,(count,m,ar)=max(gr.items(),key=lambda g:g[1][0]);y,x=np.unravel_index(uniform_filter(m.astype('f'),31).argmax(),(512,512));box=(x-38,y-30,x+38,y+30);v=keys[i];out['recorte']=[v,*map(int,box)]
 for col,(label,im) in enumerate([('foto',rgb(cam/(v+'-ref.png'))),('control',ar[0]),('H17',ar[1]),('lugares',np.where(binary_dilation(m)[:,:,None],[255,0,180],ar[1]))]):
  u=Image.fromarray(np.uint8(im)).crop(box).resize((146,112));sheet.paste(u,(240*col,row*136));dr.text((240*col+3,row*136+114),name+' | '+v+' '+label,fill='black')
 summary[name]=out
(o/'veto-en-pantalla.json').write_text(json.dumps(summary,indent=2));sheet.save(o/'veto-en-pantalla.jpg',quality=97);print(summary);print(o/'veto-en-pantalla.jpg')
