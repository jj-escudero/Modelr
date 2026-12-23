from pathlib import Path
import json,sys,os,hashlib
m,h,z=map(Path,[os.environ['M25'],os.environ['M18'],os.environ['Z']]);out=[];hashes={};old=z/'atribucion-separada-de-descriptor-y-banco-01';prev=json.loads((old/'control-unilateral-robot/plan.json').read_text())['guide']
for k in ('centauro','moto','tortuga','orco','robot','traje'):
 d=m/k;d.mkdir(exist_ok=True);md=json.loads((h/k/'procedencia.json').read_text());cap=Path(md['cap']);job=Path(md['j']);req=json.loads((job/'request.json').read_text());guides=json.loads((job/'run.json').read_text())['guideSHA256']
 for name in md['refs']:
  f=Path(req['references'][name]);sig=hashlib.sha256(f.read_bytes()).hexdigest();assert sig==guides[name] and sig==hashlib.sha256((cap/(name+'.png')).read_bytes()).hexdigest()
  cached=str(old/'localidad-del-banco/original.safetensors') if sig==prev else '-'
  out.append([k,name,str(f),str(job/'parent/mesh.tmesh'),cached]);hashes[k+'/'+name]=sig
(m/'lista.tsv').write_text('\n'.join('\t'.join(s) for s in out));(m/'fotos-reales.json').write_text(json.dumps(hashes,indent=2));print(len(out),'fuentes;',sum(r[-1]!='-' for r in out),'caches reutilizables')
