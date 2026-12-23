from pathlib import Path
import os,shutil,subprocess

def executable(name):
    value=os.environ.get(name) or (os.environ.get('BLA') or 'blender' if name=='BLENDER' else '')
    if not value:raise ValueError('Set '+name+' to an executable')
    path=shutil.which(value)
    if not path:raise FileNotFoundError(value)
    return Path(path).resolve()

def render_views(mode,src,job,cameras,output,size,views,lights=None):
    cmd=[executable('BLENDER'),'-b','-t','4' if mode=='bases' else '3',
         '--python-exit-code','1','-P',Path(__file__).with_name('render.py'),'--',
         mode,src,job,cameras,output,str(size),','.join(views)]
    if lights is not None:cmd.append(lights)
    with output.with_suffix('.log').open('xb') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
