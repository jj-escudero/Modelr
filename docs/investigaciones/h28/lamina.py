from pathlib import Path
import numpy as np,sys,os
from PIL import Image,ImageDraw
s=(Path(os.environ['M28'])/'cotejar.py').read_text();exec(s[:s.index('metrics={}')]);assert views
sheet=Image.new('RGB',(4*232,len(md['refs'])*248),'white');dr=ImageDraw.Draw(sheet)
for row,v in enumerate(md['refs']):
 y,x=np.array(win[v])//2
 for col,im in enumerate(raws[v]):
  geo=(np.fromfile(cap/(v+'-p.f32'),'<f4').reshape(512,512,3)<.99999).any(2);a=Image.fromarray(np.uint8(np.where(geo[:,:,None],im,255).clip(0,255)));p=a.crop((x,y,x+256,y+256)).resize((227,227),Image.Resampling.LANCZOS);sheet.paste(p,(col*232,row*248));dr.text((col*232+3,row*248+229),v+' / '+['foto real','aprobado','nativo completo','generador de ventana'][col],fill='black')
sheet.save(r/'campos.jpg',quality=92)
