from pathlib import Path
import os
h,m=(Path(os.environ[k]) for k in ('M11','M15'));s=(h/'ensayo.swift').read_text()
s=s.replace('weights:MLXArray}', 'weights:MLXArray,neutral:MLXArray}')
s=s.replace('a[6*g*g]=Obs(rows:MLXArray(r),weights:MLXArray(w,[r.count,4]))',r'''let flag=try Data(contentsOf:root.appendingPathComponent("\(g)-neutro.u8"));precondition(flag.count==r.count);a[6*g*g]=Obs(rows:MLXArray(r),weights:MLXArray(w,[r.count,4]),neutral:MLXArray(Array(flag)).reshaped([1,r.count,1]))''')
s=s.replace('_ packed:MLXArray,_ heads:Int','_ packed:MLXArray,_ p:String,_ w:W,_ layer:String,_ heads:Int')
s=s.replace('var pieces=[MLXArray]()','''let gray=altCED[layer]!,np0=L2D.linear(gray,w,"\\(p).attn_refview.to_v"),np1=L2D.linear(gray,w,"\\(p).attn_refview.processor.to_v_mr")
 let nk=L2D.linear(gray,w,"\\(p).attn_refview.to_k"),npck=concatenated([np0,np1],axis:-1)
 let nv=split(npck.reshaped([1,k.dim(1),heads,2*hd]),parts:2,axis:3)[0].reshaped([1,k.dim(1),heads*hd])
 var pieces=[MLXArray]()''')
p='let piece=SoftPBR.sdpaFlat(qq,k[0...,sl,0...],vv[0...,sl,0...],heads:heads,scale:scale)'
s=s.replace(p,p.replace('let piece','let color')+'''
 let acro=SoftPBR.sdpaFlat(qq,nk[0...,sl,0...],nv[0...,sl,0...],heads:heads,scale:scale)
 let piece=MLX.where(plan.neutral .> 0,acro,color)''')
s=s.replace('static func refAttn(_ refNorm: MLXArray, _ cond: MLXArray, _ w: W, _ p: String,','static func refAttn(_ refNorm: MLXArray, _ cond: MLXArray, _ w: W, _ p: String, _ layer:String,').replace(',q,k,packed,heads,dimHead,scale)',',q,k,packed,p,w,layer,heads,dimHead,scale)').replace('refAttn(refNorm0, cond, w, p, heads:','refAttn(refNorm0, cond, w, p, layerName, heads:')
p='let trace=try JSONSerialization'
s=s.replace(p,'''// Only source colour is ablated. Learned reference text, VAE, dual UNet and per-guide pooling are native.
let coeff=MLXArray([Float(0.2126),Float(0.7152),Float(0.0722)]);var greyLat=[MLXArray]()
for key in keys.prefix(4){
 let image=prepRGB(cap.appendingPathComponent(key+".png").path,512),y=sum(image*coeff,axis:2,keepDims:true)
 let zg=enc([broadcast(y,to:image.shape)]);eval(zg);greyLat.append(zg)
}
let (altCED,_,_)=wrap.prepare(refLat:concatenated(greyLat,axis:0).expandedDimensions(axis:0),dinoHidden:ds,posmap:pm,H:64,nGen:6)
'''+p)
s=s.replace('"por-foto"','"acromatico"');assert 'refAttn(refNorm0, cond, w, p, layerName, heads:' in s and 'let acro=' in s
(m/'ensayo.swift').write_text(s)
for f in ['qa.py','anchura.py','axiales.py','cotejo_dos_fotos.py','localizar_veto.py']:
 y=(h/f).read_text().replace("os.environ['M11']","os.environ['M15']").replace("'por-foto'","'acromatico'").replace('H11 por foto','H15 acromatico').replace("'H11'","'H15'").replace('correctas_ambas_h11','correctas_ambas_h15');(m/f).write_text(y)
