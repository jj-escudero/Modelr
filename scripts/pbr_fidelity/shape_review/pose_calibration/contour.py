"""Small physical rotations of the camera; NEVER a free image warp.
A silhouette may be compatible with different interior point assignments."""
import ctypes
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
class Raster:
    def __init__(self,lib):
        self.lib=ctypes.CDLL(str(lib))
        self.f=self.lib.render_ortho
        ptr=np.ctypeslib.ndpointer
        self.f.argtypes=[ptr('float64',flags='C_CONTIGUOUS'),ctypes.c_int,ptr('int32',flags='C_CONTIGUOUS'),ctypes.c_int,ctypes.c_int,ptr('int32',flags='C_CONTIGUOUS'),ptr('float32',flags='C_CONTIGUOUS'),ptr('float32',flags='C_CONTIGUOUS')]
        self.f.restype=ctypes.c_int
    def __call__(self,v,faces,n):
        v=np.asarray(v,dtype='d');f=np.asarray(faces)
        # Native routine expects exactly 3 contiguous coordinates and indices
        # per row. Validate BEFORE narrowing integers or crossing the C ABI.
        if (v.ndim!=2 or v.shape[1]!=3 or not 3<=len(v)<=2**29 or not np.isfinite(v).all()
                or f.ndim!=2 or f.shape[1]!=3 or not 1<=len(f)<=2**29
                or not np.issubdtype(f.dtype,np.integer) or f.min()<0 or f.max()>=len(v)
                or not isinstance(n,(int,np.integer)) or not 2<=n<=4096
                or np.abs(v).max()>1e8):
            raise ValueError('invalid native raster input')
        v=np.ascontiguousarray(v);f=np.ascontiguousarray(f,'i');id=np.empty((n,n),'i');z=np.empty((n,n),'f');ba=np.empty((n,n,2),'f')
        if not self.f(v,len(v),f,len(f),n,id,z,ba):raise ValueError('bad geometry')
        return id,z,ba
def native_frame(folder,key,nv):
    # Re-fitting a projection from quantized view buffers changes the
    # subpixel ray. Use the actual native clip/camera vertex transforms.
    pc=np.fromfile(folder/(key+'-clip.f32'),'<f4').reshape(nv,4)
    cam=np.fromfile(folder/(key+'-cam.f32'),'<f4').reshape(nv,4)
    if not np.isfinite(pc).all() or not np.isfinite(cam).all() or (pc[:,3]!=1).any():
        raise ValueError('invalid native orthographic transform')
    return np.c_[pc[:,:2].astype('d')*.6,cam[:,2].astype('d')+1.45]
def rotate(v,yaw,pitch):
    y,p=np.radians([yaw,pitch]);a,b=np.cos(y),np.sin(y);c,d=np.cos(p),np.sin(p)
    return v@np.array([[a,0,b],[0,1,0],[-b,0,a]]).T@np.array([[1,0,0],[0,c,-d],[0,d,c]]).T
def bbox(mask):
    y,x=np.where(mask)
    if len(x)<20:raise ValueError('empty silhouette')
    return np.array([x.min(),y.min()]),np.array([x.max(),y.max()])
def project(v,n,scale,shift):
    c=v.copy();c[:,:2]=c[:,:2]*scale+shift;return c
def fit_box(v,mask):
    # Same input extents for every pose. Preserve aspect ratio; no row-based warp.
    lo,hi=bbox(mask);a,b=v[:,:2].min(0),v[:,:2].max(0);w=b-a
    scale=(w@(hi-lo))/(w@w)
    return scale,(lo+hi-scale*(a+b))/2
def edges(mask):
    y,x=np.where(mask&~nd.binary_erosion(mask,np.ones((3,3),bool)))
    return np.stack((x,y),1)
def sectors(x,center):
    theta=np.arctan2(x[:,1]-center[1],x[:,0]-center[0]);return np.floor((theta+np.pi)*8/(2*np.pi)).astype(int)%8
def distances(candidate,truth,center):
    """Bidirectional mean capped at eight pixels by octant. Known shared bbox
    is NOT held out. Neither RGB nor object labels enter any score."""
    out=[]
    for i in range(8):
        a,b=[t[sectors(t,center)==i] for t in (candidate,truth)]
        if min(len(a),len(b))<4:out.append(8.);continue
        ds=[cKDTree(y).query(x)[0].clip(0,8).mean() for x,y in ((a,b),(b,a))]
        out.append(np.mean(ds))
    return np.array(out)
def select(errors,points,angles):
    # points: screen coordinates of a fixed, geometry-only vertex probe.
    e=np.asarray(errors);p=np.asarray(points);angles=list(angles);base=angles.index((0,0))
    if e.shape!=(len(angles),8) or p.shape[0]!=len(angles) or p.ndim!=3 or p.shape[-1]!=2 or not (np.isfinite(e).all() and np.isfinite(p).all()):raise ValueError('invalid camera measurements')
    votes=[];baseError=e[base].mean();best=int(e.mean(1).argmin())
    for i in range(4):
        test=(np.arange(8)%4)==i;train=e[:,~test].mean(1);j=int(train.argmin());plaus=np.where(train<=train[j]+.12)[0]
        spread=float(np.max(np.percentile(np.linalg.norm(p[plaus]-p[best],axis=2),90,axis=1)))
        votes.append(dict(winner=angles[j],heldGain=float(e[base,test].mean()-e[j,test].mean()),spread=spread))
    accept=(best!=base and all(v['heldGain']>.20 and v['spread']<2.5 for v in votes))
    return (best if accept else base),dict(best=angles[best],used=angles[best if accept else base],base=float(baseError),bestError=float(e[best].mean()),folds=votes)
