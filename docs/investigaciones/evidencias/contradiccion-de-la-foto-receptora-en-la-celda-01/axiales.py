from pathlib import Path
import numpy as np, os
from PIL import Image,ImageDraw
q=Path(os.environ['M17']);s=(q/'qa.py').read_text();exec(s.split('out={')[0])
r=Image.new('RGB',(960,520),'#ededed');dr=ImageDraw.Draw(r)
for j,(key,roi) in enumerate([('top',(163,180,346,322)),('bottom',(157,170,353,331)),('back',(171,13,339,124))]):
 for i,pic in enumerate(tiles[key]):
  im=pic.crop(roi);im.thumbnail((235,140));r.paste(im,(240*i+(240-im.width)//2,j*173));dr.text((240*i+3,j*173+147),key+' | '+['foto registrada','mejor GLB s/luz','control nativo','H17 contradiccion'][i],fill='black')
r.save(q/'detalle-axial.jpg',quality=97)
