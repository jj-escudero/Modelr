"""Constrain an already proposed relief trajectory using independent shape witnesses.
Pure geometric test, not a recess detector. Intensities validate the reference ridge;
they never become albedo or bump amplitude. Rejection means keep the input intact."""
import numpy as np

def respaldar(rect_x, intensidades, ordenadas, receptor_x, alturas, espesor_guia, espesor_receptor):
    rect_x, intensidades, ordenadas, receptor_x, alturas = map(
        lambda v: np.asarray(v, dtype=float), (rect_x, intensidades, ordenadas, receptor_x, alturas))
    if (rect_x.ndim!=1 or ordenadas.ndim!=1 or len(ordenadas)<3 or len(rect_x)<6
        or intensidades.shape!=(len(ordenadas),len(rect_x)) or receptor_x.ndim!=1 or len(receptor_x)<5
        or alturas.ndim!=2 or alturas.shape[0]!=len(receptor_x) or alturas.shape[1]<2
        or not all(np.isfinite(v).all() for v in (rect_x,intensidades,ordenadas,receptor_x,alturas,espesor_guia,espesor_receptor))
        or min(espesor_guia,espesor_receptor)<=0 or (np.diff(ordenadas)<=0).any()
        or np.ptp(rect_x)<=0 or (np.diff(receptor_x)<=0).any()):
        return None, {'usar':False,'motivo':'muestras insuficientes o inválidas'}
    weights=np.maximum((intensidades[0]+intensidades[-1])/2-intensidades-6,0)
    mass=weights.sum(0);mask=mass>0
    if mask.sum()<max(5,int(np.ceil(.75*len(mask)))) or np.unique(rect_x[mask]).size<5:
        return None, {'usar':False,'motivo':'sin rasgo transversal en la guía'}
    centre=ordenadas@(weights[:,mask]/mass[mask]);x=rect_x[mask]
    err=np.quantile(abs(centre-np.polyval(np.polyfit(x,centre,1),x)),.95)
    mid=np.median(alturas,axis=1);pred=np.polyval(np.polyfit(receptor_x,mid,1),receptor_x)
    dev=np.max(abs(alturas-pred[:,None]))
    ok=bool(err<espesor_guia*.15 and dev<espesor_receptor*.5)
    return (pred if ok else None),dict(usar=ok,error_guia_p95=round(float(err),2),error_receptor_max=round(float(dev),2),semiespesor=espesor_receptor/2)
