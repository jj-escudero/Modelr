"""Compose only unambiguous edits from independent hypotheses against the SAME baseline.
On incompatible proposals abstain. Preserve atlas size and all non-colour data."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from material_vote import keys,sample
def compose(basefile,cams,out,inputs,detail=None):
 out.mkdir(exist_ok=False);base=np.array(Image.open(basefile).convert('RGB'))
 result=base.copy();changed=np.zeros(base.shape[:2],bool);conflict=changed.copy();stats={}
 for f in inputs:
  a=np.asarray(Image.open(f).convert('RGB'));assert a.shape==base.shape
  delta=(base!=a).any(-1);both=changed&delta
  clash=both&(abs(result.astype('i2')-a.astype('i2')).max(-1)>10)
  stats[str(f)]={'changed':int(delta.sum()),'overlap':int(both.sum()),'contradiction':int(clash.sum())}
  result[delta&~changed]=a[delta&~changed];conflict|=clash;changed|=delta
 result[conflict]=base[conflict]
 if detail:
  # Band / material decisions change what surface detail is appropriate. Do not
  # project residuals derived from the replaced pigment back into these texels.
  from scipy import ndimage as nd
  d=np.asarray(Image.open(detail).convert('RGB'));assert d.shape==base.shape
  delta=(d!=base).any(-1);protect=nd.binary_dilation(changed,iterations=1)
  take=delta&~protect;result[take]=d[take]
  stats[str(detail)]={'applied_detail':int(take.sum()),'excluded_at_material_edits':int((delta&protect).sum())}
 Image.fromarray(result).save(out/'albedo.png')
 for k in keys:
  uv=np.fromfile(cams/f'{k}.f32','f').reshape(512,512,4);im=sample(result,uv[:,:,1]*2047,uv[:,:,0]*2047)
  im[uv[:,:,3]==0]=255
  Image.fromarray(im).save(out/f'{k}-albedo.png')
 (out/'composition.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['basefile','cams','out']:p.add_argument(k,type=Path)
 p.add_argument('--detail',type=Path);p.add_argument('inputs',type=Path,nargs='+');compose(**vars(p.parse_args()))
