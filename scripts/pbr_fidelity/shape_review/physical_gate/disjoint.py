"""Experimental, expensive fallback for abstention. Every dose and final union
is measured by reimporting a GLB; projected boxes are nomination evidence only.
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from .measure import actual_taps,classify,rgb,scene,srgb
from .policy import qualifies

NAMES=('front','left','back','right','top','bottom')
METRICS=('gana','pierde','color_peor3','detalle_peor3')

def nominations(dest,cams,views,face,changed):
    hits=[]
    for lab,n in [('nativa',512),('intermedia',768)]:
        cam=cams(n);counts={}
        for key in views:
            ray=np.memmap(cam/(key+'.f32'),'<f4','r',shape=(n,n,4))
            fg=np.asarray(Image.open(cam/(key+'-mask.png')).convert('L'))>232
            p,q=[scene(dest/(tag+'-'+lab),key) for tag in ('padre','oferta')]
            if not np.array_equal(p[...,3],q[...,3]):raise ValueError('silhouette mismatch')
            m=nd.distance_transform_edt((p[...,3]>.99)&(ray[...,3]>0)&fg)>5*n/512
            ref=rgb(cam/(key+'-ref.png'));e,t=[abs(srgb(z[...,:3])-ref).mean(2) for z in (p,q)]
            g=classify(e,t,20,2,m)['wrong_to_right'];ix,w=actual_taps(ray[g,:2],face.shape)
            owners=face.ravel()[ix];h=owners[np.arange(len(ix)),w.argmax(1)]
            safe=(h>=0)&((w*(owners==h[:,None])).sum(1)>.98)
            for i,c in zip(*np.unique(h[safe],return_counts=True)):counts[int(i)]=counts.get(int(i),0)+int(c)
        hits.append(counts)
    return {i:min(hits[0][i],hits[1][i]) for i in sorted(hits[0].keys()&hits[1].keys()&set(np.unique(face[changed])))}

def boxes(job,views,ids):
    raw=np.fromfile(job/'mesh.tmesh','<u4');nv,nf=map(int,raw[:2])
    if len(raw)!=2+8*nv+3*nf:raise ValueError('invalid mesh')
    p=raw[2:2+3*nv].view('<f4').reshape(-1,3)[:,[0,2,1]]*[-1,1,-1]
    p-=(p.max(0)+p.min(0))/2;p*=.575/np.linalg.norm(p,axis=1).max()
    triangles=raw[-3*nf:].reshape(-1,3)[ids];bykey={}
    for key in views:
        v=np.memmap(job/f'view{NAMES.index(key)}.bin','<f4','r',shape=(512,512,8))
        y,x=np.where(v[...,7]>0);y,x=y[::17],x[::17]
        a=np.c_[v[y,x,:3],np.ones(len(y))];b=np.c_[y,x];M=np.linalg.lstsq(a,b,rcond=None)[0]
        if not len(a) or not np.all(abs(a@M-b)<.25):raise ValueError('invalid orthographic camera fit')
        xy=(np.c_[p,np.ones(len(p))]@M)[triangles]
        bykey[key]={h:(lo,hi) for h,lo,hi in zip(ids,xy.min(1)-8,xy.max(1)+8)}
    return bykey

def groups(scores,bykey):
    # Bound peak adjacency storage, independently color each chunk. No cutoff on faces.
    ids=sorted(scores);result=[]
    for start in range(0,len(ids),512):
        hs=ids[start:start+512];conf=np.zeros((len(hs),len(hs)),bool)
        for t in bykey.values():
            lo,hi=np.asarray([t[h] for h in hs]).transpose(1,0,2)
            conf|=((lo[:,None]<=hi[None,:])&(hi[:,None]>=lo[None,:])).all(2)
        np.fill_diagonal(conf,False);color=np.full(len(hs),-1)
        while (color<0).any():
            j=max(np.flatnonzero(color<0),key=lambda j:(len(set(color[conf[j]])-{-1}),conf[j].sum(),scores[hs[j]],-hs[j]))
            used=set(color[conf[j]]);c=0
            while c in used:c+=1
            color[j]=c
        result.extend([[hs[j] for j in np.flatnonzero(color==c)] for c in sorted(set(color))])
    return sorted(result,key=lambda g:(-len(g),-sum(scores[h] for h in g),min(g)))

def compose(a,b,face,doses):
    f=np.zeros(int(face.max())+1,'f4')
    for h,v in doses.items():f[h]=v
    weight=np.where(face>=0,f[face.clip(min=0)],0)
    return np.rint(a.astype('f4')+(b.astype('f4')-a)*weight[...,None]).clip(0,255).astype('B')

class Regions:
    def __init__(self,bykey,hs):
        self.bykey=bykey;self.hs=hs;self.results={h:{} for h in hs};self.spill=False
    def observe(self,lab,key,event,delta):
        n=delta.shape[0];occupied=np.zeros(delta.shape,bool)
        for h in self.hs:
            lo,hi=np.asarray(self.bykey[key][h])*(n-1)/511
            region=tuple(slice(max(0,min(n,int(np.ceil(a)))),max(0,min(n,int(np.floor(b))+1))) for a,b in zip(lo,hi))
            if occupied[region].any():raise ValueError('overlapping attribution boxes')
            occupied[region]=True
            self.results[h].setdefault(lab,{})[key]={k:int(np.count_nonzero(v[region])) for k,v in event.items()}
        outside=~occupied
        self.spill |= any(np.any(a&outside) for a in (*event.values(),delta))
    def options(self,views,fraction,best):
        for h,report in self.results.items():
            if qualifies(report,views):
                strength=min(sum(r['gana'] for r in report[l].values()) for l in ('nativa','intermedia'))
                if h not in best or (strength,-fraction)>best[h][0]:best[h]=((strength,-fraction),fraction)

def search(parent,dest,cams,views,face,a,b,test,record):
    scores=nominations(dest,cams,views,face,(a!=b).any(2))
    if not scores:return None
    bykey=boxes(parent.parent,views,sorted(scores));batches=groups(scores,bykey)
    record('disjoint-plan.json',dict(groups=batches,scores=scores))
    for idx,hs in enumerate(batches,1):
        prefix=f'disjoint-{idx:03d}';best={}
        for dose in (.25,.5):
            tag=prefix+f'-{int(100*dose)}';r=Regions(bykey,hs)
            test(tag,compose(a,b,face,dict.fromkeys(hs,dose)),observe=r.observe)
            record(tag+'-boxes.json',dict(spill=r.spill,faces=r.results));r.options(views,dose,best)
        if not best:continue
        doses={h:v[1] for h,v in best.items()};trial=compose(a,b,face,doses);r=Regions(bykey,doses)
        good,candidate,results,_=test(prefix+'-union',trial,observe=r.observe)
        record(prefix+'-selection.json',dict(doses=doses,spill=r.spill,full_frame_passed=good))
        if good and not r.spill:return trial,candidate,results
    return None

def supported(doc,views):
    tables=doc.get('scales')
    if doc.get('all_scales_supported') is not True or not isinstance(tables,dict) or set(tables)!={'1024','1280','1536'}:
        return False
    for table in tables.values():
        if not isinstance(table,dict) or set(table)!=set(views):return False
        for row in table.values():
            if not isinstance(row,dict):return False
            if any(type(row.get(k)) is not int or row[k]<0 for k in ('visible','gains','losses','worse_color_over3','worse_detail_over3')):return False
            if row['visible']<=0 or row['gains']>row['visible'] or any(row[k] for k in ('losses','worse_color_over3','worse_detail_over3')):return False
        if not any(row['gains'] for row in table.values()):return False
    return True

def audited(parent,dest,cams,views,face,a,b,test,record):
    result=search(parent,dest,cams,views,face,a,b,test,record)
    if result is None:return None
    from .audit_scales import run
    from .gate import sha
    trial,glb,results=result;png=glb.with_suffix('.png');audit=dest/'disjoint-reserve'
    # Freeze first physically admissible compound. No subsequent search on rejection.
    light=cams(512).parent/'luces.json';before=tuple(map(sha,(glb,png,parent/'checkpoint.glb',light)))
    run(parent,glb,png,light,audit)
    doc=json.loads((audit/'audit.json').read_text())
    if not supported(doc,views):return None
    if before!=tuple(map(sha,(glb,png,parent/'checkpoint.glb',light))) or (doc['candidate'],doc['parent'],doc['lights'])!=(before[0],before[2],before[3]):
        return None
    return result
