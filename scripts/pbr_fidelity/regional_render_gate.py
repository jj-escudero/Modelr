"""Experimental, read-only gate for comparing a recomposed atlas's material
appearance. This gate alone cannot approve a GLB or any semantic feature.
Check the full and local render of EVERY actual camera; never let a global
mean hide a newly worse region. Compare against identically rendered control."""
import math
VIEWS=('front','left','back','right','top','bottom')
def check(rows,views=VIEWS):
    views=tuple(views)
    if not views or len(set(views))!=len(views) or not set(views)<=set(VIEWS) or set(rows)!=set(views):
        raise ValueError("incomplete or unexpected camera set")
    gains=[];losses=[];uncalibrated=[];ties=[]
    for view in views:
        if set(rows[view])!={'entera','parche'}:raise ValueError("need full and detail render")
        for crop in ('entera','parche'):
            r=rows[view][crop];n=r['muestras']
            if type(n)!=int or n<=0:raise ValueError("no measurements")
            a,b,z=[r[k] for k in ('mae_base','mae_prueba','repeticion_max')]
            if not all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in (a,b,z)):raise ValueError("invalid render evidence")
            tag=view+'/'+crop;delta=b-a
            # A different control image is not evidence that the atlas won or
            # lost, even if its change is within the observed noise.
            if z!=0:uncalibrated.append(tag)
            elif delta>0:losses.append((tag,delta))
            elif delta<0:gains.append((tag,-delta))
            else:ties.append(tag)
    return dict(passes_photometric_gate=bool(gains) and not losses and not uncalibrated,
                gains=gains,regressions=losses,ties=ties,control_mismatch=uncalibrated)
