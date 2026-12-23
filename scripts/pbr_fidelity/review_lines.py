"""One row per proposed stroke with its same-camera local source, original and outcome."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as nd
from material_vote import keys
import sys
def review(cams,trial,out):
 rows=[]
 for k in keys:
  mask=trial/f'{k}-mask.png'
  if not mask.exists():continue
  m=np.asarray(Image.open(mask))>0;labels,n=nd.label(m,structure=np.ones((3,3)))
  for tag,b in enumerate(nd.find_objects(labels),1):
   if b is None:continue
   yy,xx=np.nonzero(labels==tag);size=min(510,max(44,np.ptp(xx)+27,np.ptp(yy)+27))
   x=int(np.clip((xx.min()+xx.max()-size)/2,0,512-size));y=int(np.clip((yy.min()+yy.max()-size)/2,0,512-size));box=(x,y,x+size,y+size)
   pics=[]
   for f in [cams/f'{k}-ref.png',cams/f'{k}-albedo.png',trial/f'{k}-proposal.png']:
    im=Image.open(f).convert('RGB');pics.append(im.crop(box).resize((108,108)))
   pics.append(Image.fromarray((labels==tag).astype('B')*255).crop(box).resize((108,108)))
   rows.append((k,len(xx),pics))
 sheet=Image.new('RGB',(2*432,130*((len(rows)+1)//2)),'white');pen=ImageDraw.Draw(sheet)
 for j,(k,count,pics) in enumerate(rows):
  y=(j//2)*130;x=(j%2)*432
  for i,im in enumerate(pics):sheet.paste(im,(x+i*108,y))
  pen.text((x+3,y+109),f'{k}: {count} px   guia | original | propuesta | mascara',fill='black')
 sheet.save(out)
if __name__=='__main__':review(*map(Path,sys.argv[1:]))
