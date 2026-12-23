"""Audit visual side effects on independent oblique views; not a truth label.
Shows worst patch even if the change occupies few pixels. No semantic regions."""
from pathlib import Path
import numpy as np,json,argparse
from PIL import Image,ImageDraw
from scipy import ndimage as nd
from oblique import raster,render
from material_vote import rgb
def run(mesh,old,new,out):
 out.mkdir(exist_ok=False);maps=list(map(rgb,(old,new)));res=[];worst=None
 for el in [-70,-25,30]:
  for az in [10,100,190,280]:
   c=raster(mesh,el,az,500);a,b=[np.array(render(*c,t)).astype('i2') for t in maps];d=abs(a-b).max(2);row={'camera':[el,az],'changed_gt8':int((d>8).sum()),'max':int(d.max())};res.append(row)
   sal=nd.uniform_filter(np.maximum(d-5,0).astype('f'),15);iy,ix=np.unravel_index(sal.argmax(),sal.shape);m=sal[iy,ix]
   if worst is None or m>worst[0]:
    x=int(np.clip(ix,40,460));y=int(np.clip(iy,40,460));box=np.s_[y-40:y+40,x-40:x+40];worst=(m,a[box].copy(),b[box].copy(),d[box].copy(),[el,az,x,y])
 sheet=Image.new('RGB',(3*240,264),'white')
 for i,(l,v) in enumerate(zip(['Anterior','Ensayo','Diferencia x4'],[worst[1],worst[2],np.repeat((worst[3]*4).clip(0,255)[...,None],3,axis=2)])):
  sheet.paste(Image.fromarray(v.astype('B')).resize((240,240),Image.Resampling.NEAREST),(240*i,0));ImageDraw.Draw(sheet).text((240*i+3,243),l,fill='black')
 sheet.save(out/'zona-mayor-cambio.png');(out/'informe.json').write_text(json.dumps({'views':res,'sum_gt8':sum(r['changed_gt8'] for r in res),'peak':max(r['max'] for r in res),'crop_camera_xy':worst[4]},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['mesh','old','new','out']:p.add_argument(k,type=Path)
 run(**vars(p.parse_args()))
