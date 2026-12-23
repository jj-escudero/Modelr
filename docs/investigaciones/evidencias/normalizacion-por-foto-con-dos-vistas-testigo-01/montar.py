from pathlib import Path
import os,json,hashlib
q,m,z=(Path(os.environ[k]) for k in ('Q','M11','Z'));s=(q/'ensayo.swift').read_text();prefix=s[:s.index('struct GridLogit')]
s=prefix+r'''
struct Obs {let rows:MLXArray, weights:MLXArray}
func loadViews(_ root:URL)throws->[Int:Obs]{
 var a=[Int:Obs]()
 for g in [32,64] {let r=try Data(contentsOf:root.appendingPathComponent("\(g)-rows.i32")).withUnsafeBytes{Array($0.bindMemory(to:Int32.self))};let w=try Data(contentsOf:root.appendingPathComponent("\(g)-pesos.f32")).withUnsafeBytes{Array($0.bindMemory(to:Float.self))}
 precondition(w.count==4*r.count);a[6*g*g]=Obs(rows:MLXArray(r),weights:MLXArray(w,[r.count,4]))
 };return a
}
var logged=Set<Int>()
func shifted(_ ordinary:MLXArray,_ q:MLXArray,_ k:MLXArray,_ packed:MLXArray,_ heads:Int,_ hd:Int,_ scale:Float)->MLXArray{
 let l=q.dim(1),s=l/6
 guard let plan=gate[l] else{return ordinary}
 let nr=plan.rows.dim(0),n=s/4
 precondition(k.dim(0)==1 && k.dim(1)==s+3*n)
 let qq=take(q,plan.rows,axis:1)
 let vv=split(packed.reshaped([1,k.dim(1),heads,2*hd]),parts:2,axis:3)[0].reshaped([1,k.dim(1),heads*hd])
 var pieces=[MLXArray]()
 for j in 0..<4 {
 let sl=(j==0 ? 0:s+(j-1)*n)..<(j==0 ? s:s+j*n)
 let piece=SoftPBR.sdpaFlat(qq,k[0...,sl,0...],vv[0...,sl,0...],heads:heads,scale:scale)
 pieces.append(piece*plan.weights[0...,j].reshaped([1,nr,1]).asType(piece.dtype))
 }
 let x=pieces[0]+pieces[1]+pieces[2]+pieces[3]
 let flat=ordinary.reshaped([l,heads*hd]),updated=flat.reshaped(flat.shape)
 if !logged.contains(l){let delta=x[0]-take(flat,plan.rows,axis:0);print("delta-leer-por-foto",l,sqrt(mean(delta*delta)).item(Float.self));fflush(stdout);logged.insert(l)}
 updated[plan.rows]=x[0];return updated.reshaped(ordinary.shape)
}
'''+s[s.index('/// 2.1 PBR attention:'):]
s=s.replace('let gate=try grids(root)','let gate=try loadViews(root)').replace('keys.dropFirst().map{($0,cap.appendingPathComponent','keys.prefix(4).dropFirst().map{($0,cap.appendingPathComponent').replace('for arm in ["control","espacial"] {\nuseBias=(arm=="espacial");lat=start','for arm in ["por-foto"] {\nlat=start')
assert 'useBias' not in s and s.count('keys.prefix(4)')==1
(m/'ensayo.swift').write_text(s)
base=z/'traje-seis-desde-shape-factorial-01';j4=base/'g4-s1714655987/paint';j6=base/'g6-s1714655987/paint'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for k in ['index.bin','parent/mesh.tmesh','mesh.tmesh']+['obs%d.bin'%i for i in range(6)]:assert sha(j4/k)==sha(j6/k),k
for f in ['qa.py','anchura.py','axiales.py','cotejo_dos_fotos.py','localizar_veto.py']:
 y=(q/f).read_text().replace("os.environ['Q']","os.environ['M11']").replace("'espacial'","'por-foto'").replace('espacial 1:1','H11 por foto').replace("'H5'","'H11'").replace('correctas_ambas_h5','correctas_ambas_h11')
 if f=='localizar_veto.py':y=y.replace(' i,(count,m,ar)=max',' if not gr:\n  summary[name]=out;continue\n i,(count,m,ar)=max')
 (m/f).write_text(y)
for f in ['emisores-y-receptores-qa.npz','inscripcion-qa.json']:(m/'traje'/f).symlink_to(q/'traje'/f)
