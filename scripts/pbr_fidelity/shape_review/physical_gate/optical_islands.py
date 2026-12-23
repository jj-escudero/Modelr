"""Group frozen material receivers whose projected *neighborhoods* overlap.
A component links across cameras transitively; UV adjacency or face identity
alone cannot establish that two edits are optically independent. Nomination
only: indirect light and subpixel geometry still require real reimport."""
import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def islands(tracks,halfwidth=5):
    if not tracks or halfwidth<1:raise ValueError('missing optical tracks')
    n=len(tracks[0][0]);edges=[];labels=[]
    for xy,valid,size in tracks:
        xy=np.asarray(xy);valid=np.asarray(valid)
        if xy.shape!=(n,2) or valid.shape!=(n,) or valid.dtype!=bool or size<1 or not np.isfinite(xy).all():raise ValueError('invalid track')
        ids=np.flatnonzero(valid)
        pts=np.rint(xy[ids]).astype(int)
        if ((pts<0)|(pts>=size)).any():raise ValueError('visible point off screen')
        y,x=pts.T;mask=np.zeros((size,size),bool);mask[y,x]=True
        groups,_=nd.label(nd.maximum_filter(mask,2*halfwidth+1),structure=np.ones((3,3),bool))
        tag=groups[y,x];order=np.argsort(tag,kind='stable')
        z=ids[order];same=np.diff(tag[order])==0;edges.append((z[:-1][same],z[1:][same]));labels.append((groups,tag,ids))
    a,b=map(np.concatenate,zip(*edges));count,cc=connected_components(coo_matrix((np.ones(len(a),bool),(a,b)),shape=(n,n)),directed=False)
    images=[]
    for groups,tag,ids in labels:
        lut=np.full(int(groups.max())+1,-1,int);lut[tag]=cc[ids];images.append(lut[groups])
    return count,cc,images
