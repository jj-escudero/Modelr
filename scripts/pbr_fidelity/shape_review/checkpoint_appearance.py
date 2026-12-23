"""Installable profile support: refuse unknown configs or old decoder receipts.
This validates the neural input contract, NOT the resulting material."""
from pathlib import Path
import json,math
from PIL import Image
def options(mode,weights,capsule,keys):
 if mode=='0':return []
 if mode!='1':raise ValueError('PBR_CHECKPOINT_APPEARANCE must be 0 or 1')
 c=json.loads((Path(weights)/'dinov2-giant/preprocessor_config.json').read_text())
 expected=dict(image_processor_type='BitImageProcessor',do_resize=True,do_center_crop=True,do_convert_rgb=True,do_normalize=True,do_rescale=True,resample=3,size={'shortest_edge':256},crop_size={'height':224,'width':224},image_mean=[.485,.456,.406],image_std=[.229,.224,.225],rescale_factor=1/255)
 if any(c.get(k)!=v for k,v in expected.items()):raise ValueError('unknown DINO image processor')
 for k in keys:
  with Image.open(capsule/(k+'.png')) as im:
   if im.size!=(512,512) or im.mode!='RGBA':raise ValueError('expected a registered RGBA capsule')
 return ['--checkpoint-dino-input','--project-null-dino']
def verify_mode(mode,r):
 if mode=='0':
  if (r.get('projectedNullDino',False) is not False or r.get('dinoInputPixels',518)!=518 or r.get('dinoTokenCount',1370)!=1370 or 'nullDinoRMS' in r):raise ValueError('unsolicited DINO profile')
  return
 val=r.get('nullDinoRMS')
 if mode!='1' or r.get('projectedNullDino') is not True or r.get('dinoInputPixels')!=224 or r.get('dinoTokenCount')!=257 or type(val) not in (int,float) or not math.isfinite(val) or val<=0:raise ValueError('decoder failed to verify checkpoint DINO profile')
