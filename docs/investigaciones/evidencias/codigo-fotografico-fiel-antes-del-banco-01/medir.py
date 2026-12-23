from pathlib import Path
import os,json,sys
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter as gf,binary_erosion
m,t=(Path(os.environ[k]) for k in ('M9','T'));o=m/'orco';keys=['left','back','right'];doc={}
if sys.argv[1]=='alfa':
 for k in keys:
  a=np.array(Image.open(t/'orco'/(k+'.png')).convert('RGBA').getchannel('A').resize((512,512),Image.Resampling.BICUBIC));(a>=245).astype('B').tofile(o/(k+'-alfa.u8'))
 sys.exit(0)
s=Image.new('RGB',(3*240,3*190),'#eee');dr=ImageDraw.Draw(s)
for i,k in enumerate(keys):
 a,b,c=[np.array(Image.open(o/(k+'-'+v+'.png')).convert('RGB')).astype('f') for v in ['foto','base','ajuste']]
 mask=binary_erosion(np.fromfile(o/(k+'-alfa.u8'),'B').reshape(512,512)>0,iterations=6)
 lum=lambda x:x@np.array([.2126,.7152,.0722]);band=lambda x:lum(x)-gf(lum(x),1.4)
 edge=mask&(abs(band(a))>=4)
 doc[k]={'edge':int(edge.sum()),'err-band-native-adjusted':[float(abs(band(v)-band(a))[edge].mean()) for v in (b,c)],'err-rgb-native-adjusted':[float(abs(v-a)[mask].mean()) for v in (b,c)]}
 for j,(im,n) in enumerate([(a,'foto'),(b,'media encoder'),(c,'codigo ajustado')]):
  box=(201,116,315,317) if k!='back' else (171,202,341,443);v=Image.fromarray(im.astype('B')).crop(box);v.thumbnail((238,162));s.paste(v,(j*240+(240-v.width)//2,i*190));dr.text((j*240+5,i*190+164),k+' / '+n,fill='black')
s.save(o/'codigo-entrada.jpg',quality=97);(o/'medidas-entrada.json').write_text(json.dumps(doc,indent=2));print(doc)
sys.exit(0 if all(v['err-band-native-adjusted'][1]<v['err-band-native-adjusted'][0] and v['err-rgb-native-adjusted'][1]<v['err-rgb-native-adjusted'][0] for v in doc.values()) else 1)
