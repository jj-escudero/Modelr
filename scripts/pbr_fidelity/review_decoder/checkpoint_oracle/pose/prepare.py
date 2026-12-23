"""Call the two actual pinned upstream functions (no CUDA model import); compare
FP16 inputs reused across scales against independent copies to isolate aliasing.
This oracle fixes the input pixels; it does not claim renderer equivalence."""
from pathlib import Path
import numpy as np,json,hashlib,ast,sys
import torch
from einops import rearrange
SOURCE='664983290a63849503c64714948d97444400bd95f24ad67e3a5dc557ba5a7a68'
GRIDS=(64,32,16,8)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def run(source,root,out):
 assert sha(source)==SOURCE
 ast0=ast.parse(source.read_text());funcs=[x for x in ast0.body if isinstance(x,ast.FunctionDef) and x.name in ('compute_discrete_voxel_indice','calc_multires_voxel_idxs')];assert len(funcs)==2
 env={'torch':torch,'rearrange':rearrange};exec(compile(ast.Module(body=funcs,type_ignores=[]),str(source),'exec'),env)
 torch.set_num_threads(2);out.mkdir();report={};keys=('front','left','back','right','top','bottom')
 for case in json.loads((root/'entradas.json').read_text()):
  d=out/case;d.mkdir();views=[];hashes={};hit=[]
  for i,key in enumerate(keys):
   f=root/case/'paint'/('view%d.bin'%i);g=np.fromfile(f,'<f4').reshape(512,512,8);pos=np.where(g[...,7:] >0,(.5-g[...,:3]/1.15).clip(0,1),1);views.append(pos);hit.append(g[...,7]>0);hashes[key]=sha(f)
  positions=np.stack(views).astype('<f4');positions.tofile(d/'positions.f32');ref={}
  for tag,arr in [('raw',positions),('byte',(positions*255).astype('B').astype('f')/255)]:
   x=torch.tensor(arr).permute(0,3,1,2).unsqueeze(0).half().contiguous()
   independent={g:env['compute_discrete_voxel_indice'](x.clone(),g,8*g).permute(0,1,3,4,2).contiguous().numpy().reshape(6,g,g,3) for g in GRIDS}
   before=x.clone();result=env['calc_multires_voxel_idxs'](x,list(GRIDS),[8*g for g in GRIDS]);tab={}
   for g in GRIDS:
    cells=result[6*g*g]['voxel_indices'].numpy().reshape(6,g,g,3).astype('<i4');cells.tofile(d/(tag+str(g)+'.i32'))
    tab[g]=dict(changed_by_alias=int((cells!=independent[g]).any(3).sum()),n=cells[...,0].size)
   ref[tag]=dict(mutated_pixels=int((before!=x).any(2).sum()),grids=tab)
  ref['viewSHA256']=hashes;report[case]=ref;(out/'reference.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run(*[Path(s).resolve() for s in sys.argv[1:]])
