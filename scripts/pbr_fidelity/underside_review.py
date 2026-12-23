"""Regression contact sheet: three low views, same cameras for every atlas. Never
use the user's screen coordinates as repair masks. Include a neutral shape control."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from oblique import raster,render
from material_vote import rgb
def review(mesh,base,current,mr,out):
 tex=rgb(base);new=rgb(current);finish=rgb(mr)
 neutral=np.full((2,2,3),150,'f');mat=np.zeros((2,2,3),'f');mat[:,:,1]=190
 cams=[(-38,298),(-48,278),(-62,304)]
 sheet=Image.new('RGB',(310*len(cams),4*202),'white');d=ImageDraw.Draw(sheet)
 for i,(el,az) in enumerate(cams):
  n=700;cam=raster(mesh,el,az,n)
  ims=[render(*cam,neutral,mat),render(*cam,tex),render(*cam,new),render(*cam,new,finish)]
  box=(130,325,590,600)
  for j,im in enumerate(ims):
   im=im.crop(box).resize((310,185));sheet.paste(im,(310*i,202*j))
   d.text((310*i+3,202*j+185),f'{["Geometria neutra","Original: albedo","Candidata: albedo","Candidata: PBR"][j]}  {el}/{az}',fill='black')
 sheet.save(out)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['mesh','base','current','mr','out']:p.add_argument(k,type=Path)
 review(**vars(p.parse_args()))
