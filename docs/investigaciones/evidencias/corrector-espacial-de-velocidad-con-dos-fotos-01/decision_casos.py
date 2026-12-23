from pathlib import Path
import json,os,hashlib
m=Path(os.environ['M18']);sources={}
for k in ['centauro','moto','tortuga','orco','robot','traje']:
 d=m/k;src=json.loads((d/'procedencia.json').read_text());g=d/'gate.u8';sources[k]={'entrena':k in ['centauro','moto'],'pesaFuente':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [g,*d.glob('*-fuente.png')]},'registro':src['reg'],'geometria':src['cap']}
(m/'inscripcion.json').write_text(json.dumps(sources,indent=2))
