"""Small CPU oracle, not inference. Uses packaged DINO processor + upstream
PyTorch bicubic interpolation, actual tensors and real registered RGBA guides.
Run in a separate environment with torch 2.5/transformers 4.46/Pillow."""
from pathlib import Path
import numpy as np,torch,sys,json,hashlib
from PIL import Image
from transformers import AutoImageProcessor
from safetensors import safe_open
from safetensors.torch import save_file
def prepare(weights,cap,out):
 out.mkdir();conf=weights/'dinov2-giant';proc=AutoImageProcessor.from_pretrained(conf,local_files_only=True)
 with safe_open(conf/'model.safetensors',framework='pt') as f:position=f.get_tensor('embeddings.position_embeddings').float()
 def tag(p):return hashlib.sha256(p.read_bytes()).hexdigest()
 imgs={}
 for k in ('front','left','back','right','top','bottom'):
  p=cap/(k+'.png')
  if not p.exists():continue
  photo=Image.open(p).convert('RGBA');assert photo.size==(512,512);bg=Image.new('RGB',photo.size,'white');bg.paste(photo,mask=photo.getchannel('A'));actual=proc(images=bg,return_tensors='pt').pixel_values[0].permute(1,2,0).contiguous()
  assert actual.shape==(224,224,3);actual.numpy().tofile(out/(k+'.f32'));imgs[k]=tag(p)
 cp=position[:,1:].reshape(1,37,37,-1).permute(0,3,1,2);xp=torch.nn.functional.interpolate(cp,size=(16,16),mode='bicubic',align_corners=False);ref=torch.cat([position[:,:1],xp.permute(0,2,3,1).reshape(1,256,-1)],dim=1)
 with safe_open(weights/'hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.safetensors',framework='pt') as f:
  def wt(n):return f.get_tensor('unet.image_proj_model_dino.'+n).float()
  W,B,G,S=map(wt,['proj.weight','proj.bias','norm.weight','norm.bias'])
  null=torch.nn.functional.layer_norm(torch.nn.functional.linear(torch.zeros((1,1,1536)),W,B).reshape(1,4,1024),(1024,),G,S)
 save_file(dict(table=position,**{'d.proj.weight':W,'d.proj.bias':B,'d.norm.weight':G,'d.norm.bias':S}),out/'subset.safetensors');ref.numpy().tofile(out/'position.f32');null.numpy().tofile(out/'null.f32')
 (out/'oracle.json').write_text(json.dumps(dict(photos=imgs,processor=tag(conf/'preprocessor_config.json'),position=tag(out/'position.f32'),null_rms=float(null.square().mean().sqrt()),null_min=float(null.min()),null_max=float(null.max())),indent=2))
if __name__=='__main__':prepare(*map(Path,sys.argv[1:]))
