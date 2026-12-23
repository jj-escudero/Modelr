"""Evaluation-only moto fixture: do not treat a light reserve in a light guide
as lettering. Assess smooth neutral cushion and light body as separate surfaces."""
import json,sys,numpy as np
from pathlib import Path
from scipy import ndimage as nd
from material_vote import rgb
ref=rgb(Path(sys.argv[1]));y,x=np.indices(ref.shape[:2]);lum=ref.mean(2)
neutral=np.ptp(ref,axis=2)<25;smooth=nd.maximum_filter(lum,size=5)-nd.minimum_filter(lum,size=5)<12
masks={'asiento':neutral&smooth&(lum>32)&(lum<110)&(y>72)&(y<202)&(abs(x-256)<15),
       'carenado':neutral&smooth&(lum>190)&(y>218)&(y<259)&(abs(x-256)<15)}
r={}
for label,m in masks.items():
 a=rgb(Path(sys.argv[2]));delta=(a-ref)[m];L=delta.mean(1)
 r[label]={'pixels':int(m.sum()),'reference':np.median(ref[m],axis=0).tolist(),'rendered':np.median(a[m],axis=0).tolist(),'chroma_MAE':round(float(abs(delta-L[:,None]).mean()),1),'luma_MAE':round(float(abs(L).mean()),1)}
Path(sys.argv[3]).write_text(json.dumps(r,indent=2))
