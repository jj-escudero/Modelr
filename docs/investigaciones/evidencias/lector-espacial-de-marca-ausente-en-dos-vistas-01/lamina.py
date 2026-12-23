from leer import *
from PIL import ImageDraw
ga=Path(os.environ['GA']);sheet=Image.new('RGB',(6*157,3*144),'white');dr=ImageDraw.Draw(sheet)
for i,k in enumerate(test):
 d=m/k;target=json.loads((ga/(k+'.json')).read_text())['muestras_qa'];n,v,r=next((it for it in target if it[1]!='front'),target[0]);y,x=np.divmod(r[0],512)
 md=json.loads((h/k/'procedencia.json').read_text());reg=Path(md['reg']);xy=np.fromfile(d/(v+'-coords-qa.f32'),'f').reshape(512,512,2);src=sample(np.asarray(Image.open(d/(v+'-sensor.png')).convert('RGB')),xy).reshape(512,512,3)
 arr=[src];yy=(src@np.array([.2126,.7152,.0722]))[:,:,None]
 for q,name in [(2,'situada'),(4,'situada'),(4,'media'),(4,'descolocada')]:
  c=sample(predict(k,v,q)[name],(xy+.5)/4-.5).reshape(512,512,3);arr.append(np.clip(yy*c/np.maximum((c@np.array([.2126,.7152,.0722]))[:,:,None],.01),0,255))
 arr.append(np.asarray(Image.open(Path(md['j'])/'decoder-color.png').convert('RGB'))[:,512*('front left back right top bottom'.split().index(v)):512*('front left back right top bottom'.split().index(v)+1)])
 for j,(im,tag) in enumerate(zip(arr,['foto','sin agrupar','agrupada','solo media','descolocada','Paint nativo'])):
  pic=Image.fromarray(np.uint8(im)).crop((x-40,y-29,x+40,y+29)).resize((153,111));sheet.paste(pic,(157*j,i*144));dr.text((157*j+1,i*144+112),k+' '+v+' / '+tag,fill='black')
sheet.save(m/'estructura-leida.jpg',quality=96)
