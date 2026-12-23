"""Diagnostic only: compare two registered atlas renders to the same aligned 2D
guides, restricting evaluation to smooth interior patches away from depth jumps.
These figures do not distinguish baked-in reference lighting from true albedo."""
from pathlib import Path
import numpy as np,json,argparse
from scipy import ndimage as nd
from PIL import Image,ImageDraw
from material_vote import keys,rgb,sample
def main(cams,baseline,trial,out):
 out.mkdir(exist_ok=False)
 textures=[rgb(p) for p in (baseline,trial)]
 sheet=Image.new('RGB',(3*256,6*274),'white');report={}
 for i,k in enumerate(keys):
  if not (cams/f'{k}-ref.png').is_file():
   report[k]={'status':'no reference'};continue
  uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);ok=uv[:,:,3]>0
  z=uv[:,:,2];ref=rgb(cams/f'{k}-ref.png');lum=ref.mean(-1)
  valid=ok&(np.array(Image.open(cams/f'{k}-mask.png').convert('L'))>245)
  valid=nd.binary_erosion(valid,iterations=4)&((nd.maximum_filter(z,5)-nd.minimum_filter(z,5))<.035)&((nd.maximum_filter(lum,7)-nd.minimum_filter(lum,7))<24)
  imgs=[ref]+[sample(t,uv[:,:,1]*(len(t)-1),uv[:,:,0]*(len(t)-1)) for t in textures]
  r={'valid':int(valid.sum())}
  for label,a in zip(['original','trial'],imgs[1:]):
   d=(a-ref)[valid];ch=d-d.mean(1,keepdims=True)
   if not len(d):r[label]={'status':'no smooth correspondences'};continue
   r[label]={'chroma_MAE':round(float(abs(ch).mean()),2),'luma_MAE':round(float(abs(d.mean(1)).mean()),2)}
  report[k]=r
  for j,im in enumerate(imgs):
   im=im.copy();im[~ok]=240
   sheet.paste(Image.fromarray(im.clip(0,255).astype('B')).resize((256,256)),(256*j,274*i))
   ImageDraw.Draw(sheet).text((256*j+2,274*i+257),k+' / '+['guia','anterior','ensayo'][j],fill='black')
 (out/'informe.json').write_text(json.dumps(report,indent=2));sheet.save(out/'vistas.jpg',quality=91)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['cams','baseline','trial','out']:p.add_argument(k,type=Path)
 main(**vars(p.parse_args()))
