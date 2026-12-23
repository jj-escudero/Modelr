"""Eval-only: retain original rear-shell contrast at guide-confirmed contours.
Scores are not a proof of physical surface material or a universal metric."""
import argparse,json,numpy as np
from pathlib import Path
from scipy import ndimage as nd
from PIL import Image,ImageDraw
from material_vote import rgb,sample
def grads(im):
 L=np.log((6+im.mean(2))/255);L=nd.gaussian_filter(L,1);y,x=np.gradient(L)
 return np.stack((x,y),axis=2),np.hypot(x,y)
def evaluate(cams,baseline,alts,out):
 out.mkdir(exist_ok=False);uv=np.fromfile(cams/'back.f32','f').reshape(512,512,4);ok=uv[...,3]>0
 z=uv[...,2];y,x=np.indices(ok.shape);area=ok&(x>159)&(x<352)&(y>132)&(y<326)&((nd.maximum_filter(z,3)-nd.minimum_filter(z,3))<.025)
 ref=rgb(cams/'back-ref.png');imgs=[sample(rgb(p),uv[...,1]*2047,uv[...,0]*2047) for p in [baseline]+alts]
 rg,rm=grads(ref);bg,bm=grads(imgs[0]);threshold=np.percentile(bm[area],85)
 guide_edges=rm>np.percentile(rm[area],80);_,ind=nd.distance_transform_edt(~guide_edges,return_indices=True)
 g=rg[ind[0],ind[1]];align=(bg*g).sum(2)/(bm*np.linalg.norm(g,axis=2)).clip(1e-6)
 evidence=area&(bm>threshold)&(np.hypot(ind[0]-y,ind[1]-x)<=4)&(align>.70)
 stats={};sheet=Image.new('RGB',(215*(len(imgs)+1),225),'white')
 for i,(tag,img) in enumerate(zip(['guia','base']+[p.parent.name for p in alts],[ref]+imgs)):
  grad,mag=grads(img);ratio=(grad*bg).sum(2)/np.maximum(bm**2,1e-6)
  stats[tag]={'pixels':int(evidence.sum()),'median_ratio':round(float(np.median(ratio[evidence])),3),'below_half':round(float((ratio[evidence]<.5).mean()),3)}
  shot=Image.fromarray(img.clip(0,255).astype('B')).crop((148,125,363,328));sheet.paste(shot,(215*i,0));ImageDraw.Draw(sheet).text((215*i+3,205),tag[:30],fill='black')
 (out/'informe.json').write_text(json.dumps(stats,indent=2));sheet.save(out/'placas.jpg',quality=96)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['cams','baseline','out']:p.add_argument(k,type=Path)
 p.add_argument('alts',type=Path,nargs='+');evaluate(**vars(p.parse_args()))
