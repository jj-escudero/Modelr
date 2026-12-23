from pathlib import Path
import os
q,m=[Path(os.environ[k]) for k in ('Q','M8')]
s=(q/'ensayo.swift').read_text()
a=s.index('/// 2.1 PBR attention:')
s=s[:s.index('struct GridLogit')]+r'''
struct GridLogit {let rows:MLXArray, flags:MLXArray;let count:Int}
func grids(_ root:URL)throws->[Int:GridLogit]{
 var out=[Int:GridLogit]()
 for g in [32,64] {
 let rows=try Data(contentsOf:root.appendingPathComponent("\(g)-rows.i32")).withUnsafeBytes{Array($0.bindMemory(to:Int32.self))}
 let flags=try Data(contentsOf:root.appendingPathComponent("\(g)-conflicto.u8"))
 let L=6*g*g; precondition(!rows.isEmpty && flags.count==rows.count*L)
 out[L]=GridLogit(rows:MLXArray(rows),flags:MLXArray(Array(flags)).reshaped([rows.count,L]),count:rows.count)
 };return out
}
var useBias=false
var loggedGrids=Set<Int>()
func mvColor(_ o:MLXArray,_ q:MLXArray,_ k:MLXArray,_ v:MLXArray,_ heads:Int,_ hd:Int,_ scale:Float)->MLXArray {
 let L=q.dim(2)
 guard useBias,let grid=gate[L] else{return o}
 precondition(q.dim(0)==2 && k.dim(2)==L)
 let qq=q[0],kk=k[0].transposed(0,2,1),vv=v[0]
 let flat=o[0].transposed(1,0,2).reshaped([L,heads*hd]);var chunks=[MLXArray]()
 for start in stride(from:0,to:grid.count,by:24) {
 let end=min(start+24,grid.count),rows=grid.rows[start..<end],m=end-start
 let logits=matmul(take(qq,rows,axis:1),kk).asType(.float32)*scale
 let mask=grid.flags[start..<end,0...].expandedDimensions(axis:0).asType(.float32)
 let base=softmax(logits,axis:-1),plus=softmax(logits-mask*Float(2.7725887),axis:-1)
 let delta=matmul((plus-base).asType(vv.dtype),vv).transposed(1,0,2).reshaped([m,heads*hd])
 if start==0 && !loggedGrids.contains(L){
 print("masa-incompatible",L,mean(sum(base*mask,axis:-1)).item(Float.self),mean(sum(plus*mask,axis:-1)).item(Float.self),"delta",sqrt(mean(delta*delta)).item(Float.self));fflush(stdout);loggedGrids.insert(L)}
 let x=take(flat,rows,axis:0)+delta.asType(flat.dtype);eval(x);chunks.append(x)
 }
 let updated=flat.reshaped(flat.shape);updated[grid.rows]=concatenated(chunks,axis:0)
 return stacked([updated.reshaped([L,heads,hd]).transposed(1,0,2),o[1]],axis:0)
}
'''+s[a:]
s=s.replace('shifted(halves[0].reshaped([b, Lq, heads * dimHead]),q,k,packed,heads,dimHead,scale)','halves[0].reshaped([b, Lq, heads * dimHead])')
t='let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)'
assert s.count(t)==1
s=s.replace(t,t.replace('let o','let b0')+'\n        let o=mvColor(b0,q,k,v,heads,dimHead,scale)').replace('native-start.json','inicio-recalculado.json').replace('"espacial"','"cruce"').replace('cap.deletingLastPathComponent().appendingPathComponent("decoder-', 'URL(fileURLWithPath:trace["archivedJob"] as! String).appendingPathComponent("decoder-')
(m/'ensayo.swift').write_text(s)
