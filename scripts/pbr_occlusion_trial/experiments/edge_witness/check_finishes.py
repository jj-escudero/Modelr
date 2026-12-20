from post5 import *
size=192
uv=np.array([(0,0),(1,0),(0,1),(1,1)],float);f=np.array([(0,1,2),(2,1,3)])
rgb=np.full((size,size,3),32,np.float32);ref=rgb.copy();ref[:,:96,1:]=[235,5];ref[:,96:,1:]=[32,180]
Y,X=np.indices((size,size));conf=np.ones((size,size),'f')
patch=((X-44)**2+(Y-80)**2)<12**2
conf[patch]=0;conf[62:110,91:101]=0
damaged=ref.copy();damaged[patch,1:]=[30,165]
out=graph_fill(None,f,uv,rgb,damaged,conf)
print('Known corruption mean error',abs(damaged-ref)[patch].mean(),abs(out-ref)[patch].mean(),'undamaged boundary max change',abs(out-ref)[(conf==0)&~patch].max(),'observed max',abs(out-ref)[conf>0].max())
# Two disconnected parts right next to each other in UV, one entirely unobserved.
uv2=np.array([[0,0],[.495,0],[0,1],[.495,1],[.505,0],[1,0],[.505,1],[1,1]])
f2=np.vstack([f,f+4]);conf2=np.ones_like(conf);conf2[:,96:]=0
out2=graph_fill(None,f2,uv2,rgb,ref.copy(),conf2)
assert np.all(out2==ref),'Material crossed disconnected components'
# A fully observed mottle must survive; low brightness is not an edit permission.
rng=np.random.default_rng(907);texture=rng.integers(10,246,size=ref.shape).astype(float)
out3=graph_fill(None,f,uv,rgb,texture,np.ones_like(conf))
assert np.array_equal(out3,texture)
print('Disconnected matte/glossy parts and fully observed mottling: exact invariance.')
