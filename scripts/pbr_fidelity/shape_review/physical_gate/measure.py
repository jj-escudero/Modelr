from pathlib import Path
import numpy as np
from PIL import Image
def rgb(f):return np.array(Image.open(f).convert('RGB'),dtype='f')
def actual_taps(uv,shape):
 h,w=shape;q=(uv*[w,h]-.5).clip([0,0],[w-1,h-1]);i,j=q.astype('i').T;fx,fy=(q-q.astype('i')).T
 return np.stack([(j+v).clip(0,h-1)*w+(i+u).clip(0,w-1) for v,u in ((0,0),(0,1),(1,0),(1,1))],1),np.stack([(1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy],1)
def linear(x):x=x/255;return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)

def srgb(x):x=np.maximum(0,x);return (255*np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)).clip(0,255)
def classify(before, after, tolerance, uncertainty, visible):
    a,b,t,u=np.broadcast_arrays(*map(lambda x:np.asarray(x,dtype=float),
                                    (before,after,tolerance,uncertainty)))
    m=np.asarray(visible)
    if m.dtype!=bool or m.shape!=a.shape:
        raise ValueError("need a visibility mask for the same observations")
    if any(not np.isfinite(x[m]).all() or (x[m]<0).any() for x in (a,b,t,u)):
        raise ValueError("invalid visible residual or calibration")
    # Accept at the near boundary, reject strictly beyond the far boundary.
    ac,bc=a<=t-u,b<=t-u
    aw,bw=a>t+u,b>t+u
    gain=m&aw&bc;loss=m&ac&bw
    same=m&((ac&bc)|(aw&bw))
    ambiguous=m&~(gain|loss|same)
    return dict(visible=m,wrong_to_right=gain,right_to_wrong=loss,
                stayed_right=m&ac&bc,stayed_wrong=m&aw&bw,ambiguous=ambiguous)
def finite_frame(a):
    # Invalid channels can clip to white/black in sRGB or propagate from the
    # exterior through a detail window. Check before either operation.
    if a.ndim!=3 or a.shape[-1]!=4 or not np.isfinite(a).all():
        raise ValueError('invalid linear RGBA render')
    return a
def scene(d,key):return finite_frame(np.load(d/(key+'-entera/rgba.npy'),allow_pickle=False).astype('f'))
def face_map(j):
 data=(j/'mesh.tmesh').read_bytes();nv,nf=np.frombuffer(data,'<i4',2);uv=np.frombuffer(data,'<f4',nv*2,8+24*nv).reshape(-1,2);f=np.frombuffer(data,'<u4',nf*3,8+nv*32).reshape(-1,3)
 T=2048;atlas=np.full((T,T),-1,'i')
 for t,label in zip(uv[f]*(T-1),np.arange(nf)):
  lo=np.maximum(0,np.floor(t.min(0)).astype(int));hi=np.minimum(T-1,np.ceil(t.max(0)).astype(int));mat=(t[1:]-t[0]).T
  if abs(np.linalg.det(mat))<1e-8:continue
  y,x=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1];b=(np.stack([x,y],2)-t[0])@np.linalg.inv(mat).T;ok=(b.min(2)>=-1e-5)&(b.sum(2)<=1.00001)
  atlas[y[ok],x[ok]]=label
 return atlas
