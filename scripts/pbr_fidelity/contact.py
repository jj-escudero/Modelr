"""Diagnostic contact sheet; same-camera rows. Not a quality score."""
from pathlib import Path
import sys
from PIL import Image,ImageDraw
keys=['front','left','back','right','top','bottom']
path=Path(sys.argv[1]); decoder=Path(sys.argv[2]) if len(sys.argv)>2 else None
modes=['ref']+(['decoder'] if decoder else [])+['albedo']
n=245
im=Image.new('RGB',(6*n,len(modes)*(n+20)),'white')
for j,mode in enumerate(modes):
 for i,k in enumerate(keys):
  f=(decoder/f'original{i}.png') if mode=='decoder' else path/f'{k}-{mode}.png'
  if not f.exists(): continue
  pic=Image.open(f).convert('RGB')
  if mode=='ref': pic=Image.composite(pic,Image.new('RGB',pic.size,'white'),Image.open(path/f'{k}-mask.png').convert('L'))
  im.paste(pic.resize((n,n)),(i*n,j*(n+20)))
  ImageDraw.Draw(im).text((i*n+4,j*(n+20)+n),f'{k} / {mode}',fill='black')
im.save(path.parent/(path.name+('-stages' if decoder else '')+'.jpg'))
