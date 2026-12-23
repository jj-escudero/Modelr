"""Experimental choice between two albedo hypotheses on a registered surface.
No per-asset regions or named pigments. Calibrated 512 guides supply unary
evidence; chart-aware surface cells share a label across physical neighbours.
Seams where the two hypotheses disagree have a higher cost than seamless cuts.
Output is diagnostic, not a change to the production preset or MR.
"""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow,breadth_first_order
from material_vote import rgb,sample,keys
from occlusion_repair import charts
from confirmed_component import seam_pairs
from revisar_modelo import camera_check
import json,sys

def labels(gain,left,right,cost):
    n=len(gain); nodes=np.arange(n)
    # A positive unary pays a cost for refusing the alternative. Source side means alternative.
    u=np.r_[np.full(n,n),nodes,left,right];v=np.r_[nodes,np.full(n,n+1),right,left]
    capacity=np.r_[gain.clip(0),(-gain).clip(0),cost,cost]
    graph=coo_matrix((np.rint(capacity*64).astype('int64'),(u,v)),shape=(n+2,n+2)).tocsr()
    graph.eliminate_zeros(); cut=maximum_flow(graph,n,n+1)
    residual=graph-cut.flow;residual.eliminate_zeros()
    selected=np.zeros(n+2,bool);selected[breadth_first_order(residual,n,return_predecessors=False)]=True
    return selected[:n]

def run(job,cams,base,alternative,out):
    if out.exists():raise ValueError('new output required')
    camera_check(job,cams);A,B=map(rgb,(base,alternative))
    if A.shape!=B.shape or A.shape[:2]!=(2048,2048):raise ValueError('atlas shape mismatch')
    T=len(A);idx=np.fromfile(job/'index.bin','i4');N=len(idx);pos=np.fromfile(job/'pos.bin','f').reshape(-1,3)
    chart=charts(job/'mesh.tmesh',T,T).ravel()[idx];valid=chart>=0
    cell=(idx//T//8)*(T//8)+idx%T//8
    code=chart.astype('i8')*(T//8)**2+cell
    ids=np.full(N,-1,'i4');_,ids[valid]=np.unique(code[valid],return_inverse=True)
    n=1+int(ids.max());counts=np.bincount(ids[valid],minlength=n)
    key=np.full(T*T,-1,'i4');key[idx]=np.arange(N);key=key.reshape(T,T)
    X,Y=[m.reshape(-1,3)[idx] for m in (A,B)]
    unary=np.zeros(n);views={}
    for k in keys:
        gp=cams/(k+'-ref.png')
        if not gp.exists():continue
        g=rgb(gp);H,W=g.shape[:2];uv=np.fromfile(cams/(k+'.f32'),'f').reshape(H,W,4);z=uv[...,2]
        vis=(np.array(Image.open(cams/(k+'-mask.png')).convert('L'))>245)&(uv[...,3]>0)
        x=uv[...,0]*(T-1);y=uv[...,1]*(T-1)
        rows=key[y.round().astype(int).clip(0,T-1),x.round().astype(int).clip(0,T-1)]
        m=(nd.distance_transform_edt(vis)>2)&(nd.maximum_filter(z,3)-nd.minimum_filter(z,3)<.03)&(rows>=0)&(ids[rows]>=0)
        # Compare against a local range. Edges not precise enough to choose between
        # nearby contours cast weak votes; do not align the guide to the candidate.
        lo=nd.minimum_filter(g,(5,5,1))[m];hi=nd.maximum_filter(g,(5,5,1))[m];ref=g[m]
        def error(im):
            pix=sample(im,y[m],x[m])
            return .8*np.maximum(lo-pix,pix-hi).clip(0).mean(1)+.2*abs(pix-ref).mean(1)
        e0,e1=error(A),error(B);vote=(e0-e1).clip(-60,60)
        unary+=np.bincount(ids[rows[m]],weights=vote,minlength=n)
        views[k]=int(m.sum())
    left=[];right=[];cost=[]
    sl,sr=seam_pairs(job/'mesh.tmesh',T,key)
    for l,r in [(key[:-1],key[1:]),(key[:,:-1],key[:,1:]),(sl,sr)]:
        ok=(l>=0)&(r>=0);l,r=l[ok],r[ok];ok=(ids[l]>=0)&(ids[r]>=0)&(ids[l]!=ids[r])&(np.linalg.norm(pos[l]-pos[r],axis=1)<.01)
        l,r=l[ok],r[ok];left.append(ids[l]);right.append(ids[r])
        # Mixed branch boundary must cost more than an edge both branches already contain.
        d=lambda t:abs(t).mean(1)
        same=.5*(d(X[l]-X[r])+d(Y[l]-Y[r]))
        mixed=.5*(d(X[l]-Y[r])+d(Y[l]-X[r]))
        cost.append(.12+.16*(mixed-same).clip(0,100))
    select=labels(unary-.08*counts,np.concatenate(left),np.concatenate(right),np.concatenate(cost))
    take=valid&select[ids];result=A.copy();result.reshape(-1,3)[idx[take]]=Y[take]
    out.mkdir();Image.fromarray(result.astype('B')).save(out/'albedo.png')
    rep=dict(celdas=n,elegidas=int(select.sum()),texels=int(take.sum()),vistas=views)
    (out/'informe.json').write_text(json.dumps(rep,indent=2));return rep
def from_glbs(job,cams,base_glb,donor_glb,out):
    import io
    from revisar_modelo import mesh_check,getmaps
    from verify_comparison import read,verify
    from export_comparison import export
    job,cams,base_glb,donor_glb,out=map(Path.resolve,(job,cams,base_glb,donor_glb,out))
    if out.exists() or not out.parent.is_dir() or any(out.is_relative_to(p) for p in (job,cams)):
        raise ValueError('output must be new and outside captures')
    for glb in (base_glb,donor_glb):mesh_check(glb,job)
    src,finish=getmaps(*read(base_glb));alt,_=getmaps(*read(donor_glb))
    if src!=(job/'albedo.png').read_bytes() or finish!=(job/'mr.png').read_bytes():
        raise ValueError('base GLB is not the captured job')
    if not any(row['guide'] for row in camera_check(job,cams).values()):raise ValueError('no registered guides')
    if src==alt:
        out.mkdir();report={'estado':'sin cambios: mapas idénticos'}
    else:
        report=run(job,cams,io.BytesIO(src),io.BytesIO(alt),out)
        if not np.array_equal(rgb(out/'albedo.png'),rgb(job/'albedo.png')):
            dest=out/'experimental.glb';export(base_glb,out/'albedo.png',dest)
            report['verificacion']=verify(base_glb,dest,out/'albedo.png')
        report['estado']='experimental; revisar costuras y márgenes' if 'verificacion' in report else 'sin cambios'
    (out/'informe.json').write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('job','cams','base_glb','donor_glb','out'):parser.add_argument(key,type=Path)
    print(from_glbs(**vars(parser.parse_args())))
