from pathlib import Path
import numpy as np,json,hashlib,os
from PIL import Image,ImageDraw
m,h,z=(Path(os.environ[k]) for k in ('M13','J','Z'))
# Reuse the exact registered evaluation, all four albedos on the same cameras with frozen orange rule.
s=(m/'qa.py').read_text();exec(s.split('out={')[0]);q=np.array(Image.open(h/'traje/pulso-color.png').convert('RGB')).astype('f')
out={};sheet=Image.new('RGB',(5*225,4*158),'#eee');dr=ImageDraw.Draw(sheet)
regions=[('right',(196,62,326,218)),('top',(163,180,346,322)),('back',(171,13,339,124)),('left',(208,12,322,90))]
for i,k in enumerate(keys):
 uv=np.fromfile(cam/(k+'.f32'),'<f4').reshape(512,512,4);ok=uv[:,:,3]>0;fg=np.array(Image.open(cam/(k+'-mask.png')).convert('L'))>245;safe=edt(ok&fg)>4
 guide=np.asarray(tiles[k][0],dtype='f');gt=orange(guide)&safe;col=tiles[k][:3]+[Image.fromarray(q[:,i*512:(i+1)*512].astype('B')),tiles[k][3]]
 row={}
 for n,pic in zip(['aprobado','control','H3','H13'],col[1:]):
  pred=orange(np.asarray(pic,dtype='f'))&safe;row[n]=dict(iou=round(float((gt&pred).sum()/(gt|pred).sum()),4),fp3=int((pred&(edt(~gt)>3)).sum()),fn3=int((gt&(edt(~pred)>3)).sum()))
 # Benchmark of the approved material is based on the floating-point bilinear sample, not the 8-bit display tile.
 for nn,rr in zip(('aprobado','control','H13'),res[k]['best_control_fit']):
  row[nn]=dict(iou=rr['same_px_iou'],fp3=rr['off_gt3'],fn3=rr['miss_gt3'])
 out[k]=row
 for ii,(kk,box) in enumerate(regions):
  if k!=kk:continue
  for jj,(im,name) in enumerate(zip(col,['foto','aprobado sin luz','control','H3','H13'])):
   c=im.crop(box);sc=min(214/c.width,128/c.height);c=c.resize((int(c.width*sc),int(c.height*sc)),Image.Resampling.BICUBIC);sheet.paste(c,(jj*225+(225-c.width)//2,ii*158));dr.text((jj*225+3,ii*158+134),k+' / '+name,fill='black')
(m/'cuatro-albedos.json').write_text(json.dumps(out,indent=2));sheet.save(m/'cuatro-albedos.jpg',quality=97);print(out)
