from material_graph import graph_fill
import numpy as np
size=192
uv=np.array([(0,0),(1,0),(0,1),(1,1)],float);f=np.array([(0,1,2),(2,1,3)])
rgb=np.full((size,size,3),32,np.float32);ref=rgb.copy();ref[:,:96,1:]=[235,5];ref[:,96:,1:]=[32,180]
Y,X=np.indices((size,size));conf=np.ones((size,size),'f')
patch=((X-44)**2+(Y-80)**2)<12**2
conf[patch]=0;conf[62:110,91:101]=0
damaged=ref.copy();damaged[patch,1:]=[30,165]
out=graph_fill(f,uv,rgb,damaged,conf)
print('Known corruption mean error',abs(damaged-ref)[patch].mean(),abs(out-ref)[patch].mean(),'undamaged boundary max change',abs(out-ref)[(conf==0)&~patch].max(),'observed max',abs(out-ref)[conf>0].max())

assert np.array_equal(out,ref), "Repair must recover the defect without moving the finish boundary"
