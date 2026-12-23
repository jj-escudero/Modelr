"""Independent CPU render of the saved painted mesh. Orthographic camera, unlit albedo
or fixed analytic GGX lighting (diagnostic, not a match for the macOS viewer)."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from material_vote import sample,rgb
import argparse
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-10)
def raster(mesh,e,a,size):
 words=np.fromfile(mesh,'<u4');nv,nf=words[:2].astype(int);v=words[2:2+3*nv].view('f').reshape(-1,3)
 n=words[2+3*nv:2+6*nv].view('f').reshape(-1,3);uv=words[2+6*nv:2+8*nv].view('f').reshape(-1,2);f=words[2+8*nv:].reshape(nf,3)
 v=v[:,[0,2,1]]*[-1,1,-1];n=n[:,[0,2,1]]*[-1,1,-1]
 v-=(v.max(0)+v.min(0))/2;v*=.575/np.linalg.norm(v,axis=1).max()
 az=np.deg2rad(a+90);el=np.deg2rad(-e)
 eye=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
 right=np.array([-np.sin(az),np.cos(az),0]);up=np.cross(eye,right)
 pos=v@np.stack([right,up,eye]).T;pos[:,:2]=(pos[:,:2]/1.2+.5)*(size-1)
 depth=np.full((size,size),-np.inf); attrs=np.zeros((size,size,5),'f')
 fields=np.column_stack([uv,n]);front=np.array(eye)
 for tri in f:
  coords=pos[tri,:2];mi=np.maximum(np.ceil(coords.min(0)).astype(int),0);ma=np.minimum(np.floor(coords.max(0)).astype(int),size-1)
  if (ma<mi).any():continue
  t=coords[1:]-coords[0];det=t[0,0]*t[1,1]-t[0,1]*t[1,0]
  if abs(det)<1e-9:continue
  xx=np.arange(mi[0],ma[0]+1)[None,:]-coords[0,0]; yy=np.arange(mi[1],ma[1]+1)[:,None]-coords[0,1]
  p=(xx*t[1,1]-yy*t[1,0])/det;q=(yy*t[0,0]-xx*t[0,1])/det
  d=pos[tri[0],2]+p*(pos[tri[1],2]-pos[tri[0],2])+q*(pos[tri[2],2]-pos[tri[0],2])
  sl=np.s_[mi[1]:ma[1]+1,mi[0]:ma[0]+1];win=(p>=0)&(q>=0)&(p+q<=1)&(d>depth[sl])
  depth[sl][win]=d[win];attrs[sl][win]=fields[tri[0]]+p[win,None]*(fields[tri[1]]-fields[tri[0]])+q[win,None]*(fields[tri[2]]-fields[tri[0]])
 return attrs,np.isfinite(depth),front
def render(attrs,mask,eye,tex,mr=None):
 u,v=attrs[:,:,0],attrs[:,:,1];col=sample(tex,v*(len(tex)-1),u*(len(tex)-1))/255
 if mr is not None:
  n=unit(attrs[:,:,2:]); n=np.where((n@eye<0)[:,:,None],-n,n)
  light=unit(np.array([-.45,.65,-.7]));half=unit(light+eye)
  m=sample(mr,v*(len(mr)-1),u*(len(mr)-1))/255;rough=m[:,:,1].clip(.075,1);metal=m[:,:,2,None]
  nl=(n@light).clip(0,1);nv=(n@eye).clip(.01,1);nh=(n@half).clip(0,1);vh=np.dot(eye,half)
  a2=rough**4;k=(rough+1)**2/8
  D=a2/(np.pi*(nh**2*(a2-1)+1)**2).clip(1e-8)
  G=nl/(nl*(1-k)+k)*nv/(nv*(1-k)+k)
  lin=np.where(col<=.04045,col/12.92,((col+.055)/1.055)**2.4)
  f0=.04*(1-metal)+lin*metal;F=f0+(1-f0)*(1-vh)**5
  shaded=.22*lin+nl[:,:,None]*(lin*(1-F)*(1-metal)+F*(D*G/(4*nl*nv).clip(.0001))[:,:,None]*np.pi)
  col=np.where(shaded<=.00313,12.92*shaded,1.055*np.maximum(shaded,0)**(1/2.4)-.055)
 col[~mask]=1;return Image.fromarray((col.clip(0,1)*255).round().astype('B'))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['mesh','base','candidate','mr','out']:p.add_argument(k,type=Path)
 p.add_argument('--angles',default='25,55;55,22;40,155');p.add_argument('--size',type=int,default=540)
 a=p.parse_args();angles=[tuple(map(float,s.split(','))) for s in a.angles.split(';')];n=a.size
 sheet=Image.new('RGB',(len(angles)*n,4*(n+22)),'white')
 for i,(el,az) in enumerate(angles):
  cam=raster(a.mesh,el,az,n)
  for j,(f,light) in enumerate([(a.base,None),(a.candidate,None),(a.base,a.mr),(a.candidate,a.mr)]):
   im=render(*cam,rgb(f),rgb(light) if light else None)
   sheet.paste(im,(i*n,j*(n+22)));ImageDraw.Draw(sheet).text((i*n+4,j*(n+22)+n+2),f'{["Original","Prueba"][j%2]} / {["albedo","PBR fijo"][j//2]} / {el:g}, {az:g}',fill='black')
 sheet.save(a.out)
