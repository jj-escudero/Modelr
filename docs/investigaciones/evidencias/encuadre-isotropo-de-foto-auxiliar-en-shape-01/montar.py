from pathlib import Path
import os,json
o,h=(Path(os.environ[k]) for k in ('M21','M18'))
s=(h/'real.swift').read_text();i=s.index('let rl=');j=s.index('eval(nl,pl',i)
s=s[:i]+'''var zs=[MLXArray]();for k in keys where present.contains(k){let px=try raw(root.appendingPathComponent(k+"-situada.f32"));let z=enc([px]);eval(z);zs.append(z)}
let rl=concatenated(zs,axis:0).expandedDimensions(axis:0),ds=dino(imagenetNorm(prepRGB(front,518)).expandedDimensions(axis:0))
'''+s[j:];s=s[:s.index('let src=')]+s[s.index('let traceURL='):];s=s[:s.index(' if let c=')]+s[s.index(' lat=sched.step'):];(o/'real.swift').write_text(s.replace('for (i,t) in ts.enumerated()','for t in ts').replace('var v=vu','let v=vu').replace('"H18"','"encuadre"'))
for p in ['qa_orco.py','ampliacion_orco.py','cotejo_bordes.py']:
 (o/p).write_text((h/p).read_text().replace("os.environ['M18']","os.environ['M21']").replace("'H18'","'H21'").replace("celdas_que_recibieron_indicio","celdas_con_contraste_fotografico_H18"))
for k in ('traje','robot','orco'):
 d=o/k;mm=h/k;md=json.loads((mm/'procedencia.json').read_text());j=Path(md['j'])
 for dst,src in [('control-color.png',j/'decoder-color.png'),('control-mr.png',j/'decoder-mr.png'),('procedencia.json',mm/'procedencia.json'),('gate.u8',mm/'gate.u8'),('bordes-qa.npz',Path(os.environ['PH'])/k/'bordes-qa.npz')]:
  if not (d/dst).exists():(d/dst).symlink_to(src)
