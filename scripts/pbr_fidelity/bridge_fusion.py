"""Experimental RGB-only fusion of a registered donor, over bounded two-ended bridges.
A supplied broad proposal is NOT proof of occlusion. Inspect the JSON and controls.
"""
from pathlib import Path
import argparse, hashlib, json
from PIL import Image
from scipy import ndimage as nd
import numpy as np
from material_vote import keys, weights, rgb, sample

def med(a):return float(np.median(a))
def plane_dist(a,b):return abs(a-b).mean(axis=-1)
def descriptor(t):
 l=nd.gaussian_filter(t.mean(2),1.1);mu=nd.gaussian_filter(l,4);std=(nd.gaussian_filter((l-mu)**2,4)+16)**.5
 return np.stack([(l-mu)/std]+[(l-np.roll(l,(dy,dx),(0,1)))/std for dy,dx in [(0,3),(3,0),(2,2),(2,-2)]],axis=2).clip(-2,2)
def offsets(region,valid,oldD,guideD):
 dist=nd.distance_transform_edt(~region);y,x=np.where((dist>4)&(dist<18)&valid)
 if len(y)<40:return []
 stay=(y>23)&(x>23)&(y<488)&(x<488);y,x=y[stay],x[stay]
 if len(y)<40:return []
 middle=np.median(y);sets=[np.ones(len(y),bool),y<middle,y>=middle]
 weights=(abs(oldD[y,x]).mean(1)+.15).clip(.15,1);records=[]
 for dy in range(-22,23):
  for dx in range(-22,23):
   delta=abs(oldD[y,x]-guideD[y+dy,x+dx]).clip(0,1.2).mean(1)
   scores=[np.average(delta[k],weights=weights[k]) for k in sets]
   records.append((*scores,dy,dx))
 rr=np.array(records);return [tuple(rr[np.argmin(rr[:,i]),-2:].astype(int)) for i in range(3)]
def analyze(base,donor,old,proposal,mask,guide,depth,valid,existing_only=True):
 alpha=np.zeros(mask.shape,'f');recs=[];oldD=descriptor(old);guideD=descriptor(guide)
 # Remove small low-applied-amplitude halos; don't confuse them with a missing span.
 strong=mask&(np.linalg.norm(proposal-old,axis=2)>45)&valid
 labels,_=nd.label(strong)
 for group,box in enumerate(nd.find_objects(labels),1):
  if not box:continue
  yy,xx=np.where(labels==group);coords=np.stack([yy,xx],axis=1)
  if len(yy)<8:continue
  cen=coords.mean(0);Q=coords-cen;lam,E=np.linalg.eigh(Q.T@Q/len(Q));axis=E[:,-1];orth=E[:,0];s=Q@axis
  rec={'n':len(yy),'centreXY':cen[::-1].round(1).tolist(),'elongation':round(float(np.sqrt(lam[-1]/max(.1,lam[0]))),2)}
  recs.append(rec)
  # This is an appearance adjustment of a previously recovered stripe; a plausible
  # donor cannot establish a stripe if the current baseline has not recovered it.
  intended=proposal[yy,xx]-old[yy,xx]
  progress=((base[yy,xx]-old[yy,xx])*intended).sum(1)/np.maximum((intended*intended).sum(1),1)
  fraction=float((progress>=.5).mean());rec['existingBridgeSupport']=round(fraction,3)
  if existing_only and fraction<.6:rec['status']='bridge not established in base';continue
  if rec['elongation']<1.6:rec['status']='compact/ambiguous';continue
  width=max(1.,np.sqrt(lam[0]))
  # Query tight continuation along the two ends of the inferred centreline. In each
  # end patch require samples consistent with the historical paint and local depth.
  grid=np.indices(mask.shape).transpose(1,2,0)-cen;dist=grid@axis;side=abs(grid@orth)
  proposed=np.median(proposal[yy,xx],axis=0);zmed=med(depth[yy,xx])
  patches=[]
  for edge,end in [(s.min(),-1),(s.max(),1)]:
   t=end*(dist-edge);p=(t>0)&(t<5)&(side<width+1)&valid&~mask&(abs(depth-zmed)<.03)
   p&=np.linalg.norm(old-proposed,axis=2)<48
   patches.append(p)
  rec['endSupports']=[int(p.sum()) for p in patches]
  if min(rec['endSupports'])<3:rec['status']='two ends not confirmed';continue
  ends=np.stack([np.median(base[p],axis=0) for p in patches]);t=((s-s.min())/max(1,s.max()-s.min()))[:,None]
  interp=(1-t)*ends[0]+t*ends[1]
  if np.linalg.norm(ends[1]-ends[0])>45:rec['status']='incompatible ends';continue
  b=base[yy,xx];don=donor[yy,xx] if donor is not None else None
  # Require coherent target and comparable flanks in local guide at symmetric offsets.
  fitted=offsets(labels==group,valid,oldD,guideD);rec['offsetsYX']=[[int(y),int(x)] for y,x in fitted]
  if len(fitted)<3:rec['status']='unstable context';continue
  refs=np.stack([guide[(yy+dy).clip(0,511),(xx+dx).clip(0,511)] for dy,dx in [(0,0),(-2,0),(2,0),(0,-2),(0,2),*fitted]])
  if don is None:rec['status']='no final donor atlas';continue
  a0=med(plane_dist(b,interp));g0=np.median(plane_dist(refs,b[None]),axis=1)
  tests=[]
  for w in [.125,.25,.375,.5]:
   # Feather within the established footprint, not into skin or ear; unchanged ends pin continuity.
   soft=np.minimum(nd.distance_transform_edt(labels==group)[yy,xx]/2.5,1)*w
   v=b+soft[:,None]*(don-b);a1=med(plane_dist(v,interp));g1=np.median(plane_dist(refs,v[None]),axis=1)
   dif=g0-g1;rec0={'w':w,'endMAE':round(a1,2),'worstGuideGain':round(float(dif.min()),2),'medianGuideGain':round(med(dif),2)};tests.append(rec0)
  rec.update(baselineEndMAE=round(a0,2),baselineGuideMAE=round(med(g0),2),tests=tests)
  # No trade of a discontinuity for a better nominal colour. Permit only negligible numeric noise.
  eligible=[q for q in tests if q['endMAE']<=a0+.05 and q['worstGuideGain']>=2 and q['medianGuideGain']>=3]
  if not eligible:rec['status']='no demonstrable joint improvement';continue
  w=max(eligible,key=lambda q:q['medianGuideGain'])['w'];alpha[yy,xx]=np.minimum(nd.distance_transform_edt(labels==group)[yy,xx]/2.5,1)*w;rec['status']='accept'
 return alpha,recs

def require(cond, msg):
    if not cond:
        raise ValueError(msg)

def check_png(path,size,mask=False):
    with Image.open(path) as im:
        require(im.format=="PNG" and im.size==size,f"{path}: expected PNG {size}")
        if mask:
            require(im.mode in ("L","1"),f"{path}: expected scalar mask")
        else:
            require(im.mode in ("RGB","RGBA"),f"{path}: expected RGB or opaque RGBA")
            if im.mode=="RGBA":
                require(im.getchannel("A").getextrema()==(255,255),f"{path}: non-opaque")
        im.load()

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(job,cams,bridges,base,donor,out=None,donor_mesh=None,existing_only=True):
    if out:
        require(out.suffix.lower()==".png" and not out.exists(),"Output must be a NEW PNG")
    require(np.little_endian,"Unsupported byte order")
    h=w=2048
    for p in (base,donor):check_png(p,(w,h))
    if donor_mesh is None:
        donor_mesh=donor.parent/"mesh.tmesh"
    mesh=job/"mesh.tmesh"
    require(donor_mesh.is_file(),"Pass --donor-mesh from the same donor export")
    require(mesh.read_bytes()==donor_mesh.read_bytes(),"Donor mesh/UV differs; no transfer")
    idx=np.fromfile(job/"index.bin","<i4")
    require((job/"index.bin").stat().st_size==4*len(idx) and len(idx)>0 and idx[0]>=0 and
            idx[-1]<h*w and np.all(idx[1:]>idx[:-1]),"Invalid sparse geometry index")
    b=rgb(base);d=rgb(donor);best=np.zeros(len(idx),'f')
    report={"meshSHA256":digest(mesh),"basePNG_SHA256":digest(base),"donorPNG_SHA256":digest(donor),
            "proposalDir":str(bridges),"requireExistingBridge":existing_only,"views":{}}
    seen=0
    for i,k in enumerate(keys):
        maskpath=bridges/(k+"-mask.png");prop=bridges/(k+"-proposal.png")
        if not (maskpath.exists() or prop.exists()):
            report["views"][k]={"status":"missing proposal pair; abstained"}
            continue
        require(maskpath.exists() and prop.exists(),f"{k}: incomplete proposal pair")
        check_png(maskpath,(512,512),mask=True);check_png(prop,(512,512));seen+=1
        mask=np.array(Image.open(maskpath).convert("L"))>20
        if not mask.any():
            report["views"][k]={"marked":0}
            continue
        uvp=cams/(k+".f32")
        require(uvp.stat().st_size==512*512*16,f"{k}: invalid UV/depth map")
        uv=np.fromfile(uvp,"<f4").reshape(512,512,4);ok=uv[:,:,3]>0
        require(ok.any() and np.isfinite(uv[ok]).all() and uv[ok,:2].min()>=-.001 and
                uv[ok,:2].max()<=1.001,f"{k}: invalid visible UV/depth")
        for p in (cams/(k+"-albedo.png"),cams/(k+"-ref.png")):
            check_png(p,(512,512))
        def render(t):
            return sample(t,uv[:,:,1]*(h-1),uv[:,:,0]*(w-1))
        old=rgb(cams/(k+"-albedo.png"));guide=rgb(cams/(k+"-ref.png"))
        amap,recs=analyze(render(b),render(d),old,rgb(prop),mask,guide,uv[:,:,2],ok,existing_only)
        report["views"][k]={"marked":int(mask.sum()),"components":recs,
                            "acceptedPixels":int((amap>0).sum())}
        obs=job/f"obs{i}.bin"
        require(obs.stat().st_size==len(idx)*12,f"{k}: invalid sparse observation length")
        arr=np.memmap(obs,dtype="<f4",mode="r").reshape(-1,3)
        require(np.isfinite(arr).all() and arr[:,2].min()>=0 and
                arr[:,2].max()<=weights[i]*1.001,f"{k}: invalid observation weights/order")
        y,x,ww=arr.T;yi=y.round().astype(int).clip(0,511);xi=x.round().astype(int).clip(0,511)
        best=np.maximum(best,amap[yi,xi]*(ww/weights[i]>.01))
    require(seen>0,"No saved bridge proposal pairs")
    result=b.copy();flat=result.reshape(-1,3);v=flat[idx]
    flat[idx]=np.round(v+best[:,None]*(d.reshape(-1,3)[idx]-v))
    result=result.astype('B')
    report.update(acceptedTexels=int((best>0).sum()),changedTexels=int(np.any(result!=b,axis=2).sum()),
                  outputRGB_SHA256=hashlib.sha256(result.tobytes()).hexdigest(),dryRun=out is None)
    if out:
        with out.open("xb") as f:Image.fromarray(result).save(f,format="PNG")
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ["job","cams","bridges","base","donor"]:p.add_argument(key,type=Path)
    p.add_argument("--donor-mesh",type=Path)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument("--out",type=Path);g.add_argument("--dry-run",action="store_true")
    p.add_argument("--diagnostic-allow-unestablished",action="store_true",help="Replay the previous experiment. May alter legitimate details; prefer --dry-run.")
    args=p.parse_args()
    try:print(json.dumps(run(args.job,args.cams,args.bridges,args.base,args.donor,args.out,args.donor_mesh,not args.diagnostic_allow_unestablished),indent=2))
    except (ValueError,OSError) as exc:raise SystemExit(str(exc))
