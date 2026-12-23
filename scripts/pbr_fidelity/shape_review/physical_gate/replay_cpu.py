"""Regression only: replay *all* decisions against an explicit archived gate run.
No Blender, GPU, decoder or file access outside ARCHIVED_JOB and a temporary job.
Stub only camera exports and renders; compare the exact input GLB at each render.
"""
import hashlib,json,os,sys,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
if __package__:
    from . import gate,calibration
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from physical_gate import gate,calibration

def replay(job,offer,accepted):
    ref=job/'revision-ia-regional'
    with tempfile.TemporaryDirectory() as tmp:
        dst=Path(tmp);parent=dst/'parent'
        for path in ('parent','mesh.tmesh','request.json','run.json'): (dst/path).symlink_to(job/path)
        def cameras(cmd,**kw):
            if cmd[0]!='mock-registered-cameras':raise RuntimeError('Unexpected subprocess')
            Path(cmd[-2]).symlink_to(ref/'calibracion'/('camaras-'+cmd[-1]),target_is_directory=True)
        def recorded(mode,src,work,cam,target,n,views,lights=None):
            if work!=dst:raise AssertionError('foreign job')
            expected_s=parent/'checkpoint.glb' if mode=='bases' or target.name.startswith('padre-') else ref/(target.name.split('-')[0]+'.glb')
            assert gate.sha(src)==gate.sha(expected_s)
            assert Path(cam).resolve()==(ref/'calibracion'/f'camaras-{n}').resolve()
            if lights is not None:
                expected=ref/('alterna.json' if 'alterna' in target.name else 'calibracion/luces.json')
                a,b=[json.loads(p.read_text()) for p in (expected,lights)]
                assert set(a)==set(b)==set(views)
                for k in a:
                    assert a[k]['muestras_ajuste']==b[k]['muestras_ajuste']
                    for l in a[k]['luces']:np.testing.assert_allclose(a[k]['luces'][l],b[k]['luces'][l],rtol=1e-6,atol=1e-7)
            source=(ref/'calibracion/bases') if mode=='bases' else ref/target.name
            target.symlink_to(source,target_is_directory=True)
        with patch.object(calibration,'executable',return_value='mock-registered-cameras'),patch.object(calibration.subprocess,'run',cameras),patch.object(calibration,'render_views',recorded),patch.object(gate,'render_views',recorded):
            gate.run(parent,offer,dst/'out.f32')
        got=dst/'revision-ia-regional'
        names=['oferta.json','ranking.json','union-seleccion.json','union-fisico.json','compuesto-fisico.json','fisico.json','decision.json']
        for k in names:
            assert (got/k).exists()==(ref/k).exists(),k
            if (ref/k).exists():assert json.loads((got/k).read_text())==json.loads((ref/k).read_text()),k
        for k in ['oferta','union','compuesto']:
            for ext in ['png','glb']:
                name=f'{k}.{ext}'
                if (ref/name).exists():assert gate.sha(got/name)==gate.sha(ref/name),name
        if accepted:assert gate.sha(dst/'out.f32')==gate.sha(accepted)
        else:assert not (dst/'out.f32').exists()
        return json.loads((got/'decision.json').read_text())

if __name__=='__main__':
    if len(sys.argv) not in (3,4) or not __debug__:raise SystemExit('replay_cpu.py ARCHIVED_JOB OFFER_F32 [APPROVED_F32]')
    args=[Path(x).resolve() for x in sys.argv[1:]]
    print(json.dumps(replay(args[0],args[1],args[2] if len(args)==3 else None),indent=2))
