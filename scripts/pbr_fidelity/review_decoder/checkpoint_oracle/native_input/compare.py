"""Use the upstream's actual PIL resize and white composition before instantiating
the saved RGB processor. Raw RGB8 comparisons, including the foreground edges."""
from pathlib import Path
import numpy as np,sys,json,subprocess,hashlib
from PIL import Image
from transformers import AutoImageProcessor
def run(exe,bank,weights,out,faithful=False):
 out.mkdir();cases=json.loads(bank.read_text());proc=AutoImageProcessor.from_pretrained(weights/'dinov2-giant',local_files_only=True);tab={}
 for case,row in cases.items():
  sub=out/case;sub.mkdir()
  for k,raw in zip(('front','left','back','right','top','bottom'),row['refs']):
   d=sub/k;d.mkdir();f=Path(raw);sha=hashlib.sha256(f.read_bytes()).hexdigest();assert row['entradas_sha256'][raw]==sha
   subprocess.run([exe,f,d]+(["--faithful"] if faithful else []),check=True)
   with Image.open(f) as im:photo=im.resize((512,512)).convert('RGBA')
   bg=Image.new('RGB',photo.size,'white');bg.paste(photo,mask=photo.getchannel('A'))
   inp=proc(images=bg,do_rescale=False,do_normalize=False,return_tensors='np').pixel_values[0].transpose(1,2,0)
   stats={}
   for tag,oracle in [('vae',np.array(bg)),('dino',inp)]:
    got=np.fromfile(d/(tag+'.rgb'),'B').reshape(oracle.shape);delta=abs(got.astype('i2')-oracle);p=delta.max(2)
    stats[tag]=dict(maximum=int(p.max()),mean=float(delta.mean()),pixels_gt1=int((p>1).sum()),pixels_gt8=int((p>8).sum()),pixels=int(p.size))
   tab[case+'/'+k]=dict(sha=sha,**stats);(out/'errors.json').write_text(json.dumps(tab,indent=2))
if __name__=='__main__':run(*[Path(i).resolve() for i in sys.argv[1:5]],faithful=sys.argv[5:]==["--faithful"])
