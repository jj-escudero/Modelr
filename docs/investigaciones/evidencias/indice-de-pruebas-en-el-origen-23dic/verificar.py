from pathlib import Path
import hashlib,json,os
root=Path(os.environ['Z']);o=Path(__file__).parent
manifest={}
for k in ['M8','M9','M10','M11','M12','M13','M14','M15','M16','M17','REC','DR','M18','M19','PH','M20','M21','GA','M22','M23','M24','BS','M25','M26','M27']:
 d=Path(os.environ[k]);h={}
 # Compact receipts for input rules, code, measurements and actual output sheets; no re-inference.
 for p in sorted(d.rglob('*')):
  if not p.is_file() or '__pycache__' in p.parts:continue
  if p.suffix not in ['.py','.swift','.md','.json','.jpg','.png','.npy','.joblib','.tsv','.log','.u8','.i32','.f32','.npz'] and p.name!='lista.txt':continue
  if p.suffix=='.png' and not ('control-' in p.name or p.name.endswith(('-color.png','-mr.png'))):continue
  h[str(p.relative_to(d))]=hashlib.sha256(p.read_bytes()).hexdigest()
 manifest[k]={'dir':str(d.relative_to(root)),'sha256':h}
(o/'actas-y-laminas.json').write_text(json.dumps(manifest,indent=2))
e=Path(os.environ['E']);pr=json.loads((e/'protegidos-antes.json').read_text());me={}
for name,hash0 in pr.items():
 p=(root.parent/name);assert p.is_file();me[name]=hashlib.sha256(p.read_bytes()).hexdigest();assert me[name]==hash0,name
(o/'protegidos-verificados.json').write_text(json.dumps(me,indent=2));print('Aprobados idénticos:',len(me),'; tamaño índice:',(o/'actas-y-laminas.json').stat().st_size)
