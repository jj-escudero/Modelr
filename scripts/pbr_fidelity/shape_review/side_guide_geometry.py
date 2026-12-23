"""Preflight for strong left/right conflicts. Never swap images automatically; a
symmetric silhouette is inconclusive, not positive evidence of alignment."""
import numpy as np
from scipy import ndimage as nd
def normalize(mask,n=192):
 y,x=np.where(mask);assert len(y)>0
 cy,cx=(y.max()+y.min())/2,(x.max()+x.min())/2;s=(n-20)/max(np.ptp(x)+1,np.ptp(y)+1)
 yy,xx=np.indices((n,n));return nd.map_coordinates(mask.astype('f4'),[(yy-(n-1)/2)/s+cy,(xx-(n-1)/2)/s+cx],order=1,mode='constant')>=.5
def metric(a,b):
 def edge(m):return m^nd.binary_erosion(m)
 ea=edge(a);eb=edge(b);da=nd.distance_transform_edt(~ea)
 best=None
 for dy in (-2,0,2):
  for dx in (-2,0,2):
   bb=np.roll(b,(dy,dx),(0,1));border=np.roll(eb,(dy,dx),(0,1));d0=nd.distance_transform_edt(~border)[ea];d1=da[border]
   cham=(d0.mean()+d1.mean())/2;iou=(a&bb).sum()/(a|bb).sum()
   if best is None or cham<best[0]:best=[float(cham),float(iou),int(dx),int(dy)]
 return best
def compare_side_views(raw_alpha,render_hit):
 keys=('left','right')
 if any(m is None or m.sum()<64 or m.all() for m in raw_alpha.values()) or any(m.sum()<64 for m in render_hit.values()):
  return dict(status='indeterminate',reason='no usable cutout or geometry')
 guide={k:normalize(raw_alpha[k]) for k in keys};rend={k:normalize(render_hit[k]) for k in keys}
 dist={k:{v:metric(guide[k],rend[v]) for v in keys} for k in keys}
 gain=[dist[k][k][0]-dist[k][keys[1-i]][0] for i,k in enumerate(keys)]
 gap=metric(rend['left'],rend['right'])[0]
 # Require bidirectional evidence, and two visibly distinguishable projected outlines.
 status='contradicted' if min(gain)>.5 and gap>1 else ('supported' if max(gain)<-.5 and gap>1 else 'indeterminate')
 return dict(status=status,own_minus_opposite_edge_distance=gain,model_edge_separation=gap,comparisons=dist)
