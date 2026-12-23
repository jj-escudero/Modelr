"""Fixed-light inspection: compare colour before changing finish, then both.
Independent obliques; these do not reproduce the user's viewer lighting."""
from pathlib import Path
import argparse,numpy as np,json
from PIL import Image,ImageDraw
from material_vote import rgb
from oblique import raster,render
def audit(mesh,oldcolor,oldfinish,color,finish,out,angles,size=470):
 out.mkdir(exist_ok=False);maps=list(map(rgb,[oldcolor,oldfinish,color,finish]))
 labels=['Color anterior','Color nuevo','PBR anterior','Color nuevo, acabado anterior','PBR nuevo']
 tests=[(0,None),(2,None),(0,1),(2,1),(2,3)];angles=[tuple(map(float,s.split(','))) for s in angles.split(';')]
 sheet=Image.new('RGB',(size*len(angles),(size+20)*len(labels)),'white');report={}
 for i,(el,az) in enumerate(angles):
  cam=raster(mesh,el,az,size);ims=[]
  for j,((c,m),title) in enumerate(zip(tests,labels)):
   im=render(*cam,maps[c],maps[m] if m is not None else None);sheet.paste(im,(i*size,j*(size+20)));ImageDraw.Draw(sheet).text((i*size+4,j*(size+20)+size+2),f'{title} / {el:g}, {az:g}',fill='black');ims.append(np.asarray(im).astype('i2'))
  d=np.abs(ims[4]-ims[3]).max(2)[cam[1]];report[str((el,az))]={'pct_finish_delta_gt16':round(100*float((d>16).mean()),2)}
 sheet.save(out/'comparativa.jpg',quality=92);(out/'informe.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['mesh','oldcolor','oldfinish','color','finish','out']:p.add_argument(k,type=Path)
 p.add_argument('--angles',default='20,42;38,146');p.add_argument('--size',type=int,default=470);audit(**vars(p.parse_args()))
