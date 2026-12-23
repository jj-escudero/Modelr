"""One-to-one latent cells in different cameras observing the same 3D patch.
Does not read RGB, annotations or a candidate. Never smooths noise within a view."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from verify_proposal import VIEWS
def groups(position,normal,valid,radius):
    ids=np.flatnonzero(valid)
    if not len(ids):return []
    points=position[ids];pairs=cKDTree(points).query_pairs(float(np.max(radius[ids])),output_type='ndarray')
    if not len(pairs):return []
    a,b=ids[pairs].T;dist=np.linalg.norm(position[a]-position[b],axis=1)
    r=np.minimum(radius[a],radius[b]);ok=(a//4096!=b//4096)&(dist<r)&((normal[a]*normal[b]).sum(1)>.91)
    parent=np.arange(len(valid));sets={}
    for t in np.flatnonzero(ok)[np.argsort((dist/r.clip(1e-10))[ok],kind='stable')]:
        i,j=parent[a[t]],parent[b[t]]
        if i==j:continue
        one,two=sets.get(i,[i]),sets.get(j,[j])
        if {v//4096 for v in one}&{v//4096 for v in two}:continue
        # Reject transitive drift even if each link is individually close.
        x=np.array(one)[:,None];y=np.array(two)[None,:]
        if (np.linalg.norm(position[x]-position[y],axis=2)>=np.minimum(radius[x],radius[y])).any() or ((normal[x]*normal[y]).sum(2)<=.91).any():continue
        members=one+two;parent[members]=i;sets[i]=members;sets.pop(j,None)
    return [sorted(map(int,q)) for _,q in sorted(sets.items())]
def from_capsule(cap):
    positions=[];normals=[];flags=[];radii=[]
    tile=lambda x:x.reshape((64,8,64,8)+x.shape[2:]).swapaxes(1,2).reshape((4096,64)+x.shape[2:])
    for v in VIEWS:
        m=tile(np.load(cap/(v+'-receptor.npz'))['mask']);p=tile((.5-np.fromfile(cap/(v+'-p.f32'),'<f4').reshape(512,512,3))*1.15);n=tile(2*np.fromfile(cap/(v+'-n.f32'),'<f4').reshape(512,512,3)-1)
        if not (np.isfinite(p).all() and np.isfinite(n).all()):raise ValueError(v)
        center=p.mean(1);N=n.mean(1);N/=np.linalg.norm(N,axis=1,keepdims=True).clip(.01)
        extent=np.linalg.norm(p-center[:,None],axis=2).max(1);valid=m.all(1)&((n*N[:,None]).sum(2).min(1)>.83)&(extent<.014)
        positions.extend(center);normals.extend(N);flags.extend(valid);radii.extend(np.minimum(.0035,extent*.85))
    return groups(*map(np.asarray,(positions,normals,flags,radii)))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('capsule',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    g=from_capsule(a.capsule)
    with a.output.open('x') as f:json.dump(g,f)
    print(len(g),'groups;',sum(map(len,g)),'matched cells')
