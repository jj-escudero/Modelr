"""Single registered view / all 40 DINO layers in CPU PyTorch, one layer
resident at a time so this validation need not displace the painting model."""
import sys,gc,json
from pathlib import Path
import numpy as np,torch
from safetensors import safe_open
from transformers import Dinov2Config
from transformers.models.dinov2.modeling_dinov2 import Dinov2Embeddings,Dinov2Layer
@torch.inference_mode()
def run(conf,oracle,key,out):
 torch.set_num_threads(3);cfg=Dinov2Config.from_pretrained(conf,local_files_only=True);cfg._attn_implementation='eager'
 px=torch.from_numpy(np.fromfile(oracle/(key+'.f32'),'<f4').reshape(1,224,224,3)).permute(0,3,1,2).contiguous()
 with safe_open(conf/'model.safetensors',framework='pt') as f:
  def load(layer,p):
   d={k:f.get_tensor(p+'.'+k).float() for k in layer.state_dict()};layer.load_state_dict(d);return layer.eval()
  x=load(Dinov2Embeddings(cfg),'embeddings')(px)
  for i in range(cfg.num_hidden_layers):
   block=load(Dinov2Layer(cfg),f'encoder.layer.{i}');x=block(x)[0];del block
  x=load(torch.nn.LayerNorm(cfg.hidden_size,eps=cfg.layer_norm_eps),'layernorm')(x)
 assert x.shape==(1,257,1536) and x.isfinite().all()
 with out.open('xb') as f:x.numpy().tofile(f)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
