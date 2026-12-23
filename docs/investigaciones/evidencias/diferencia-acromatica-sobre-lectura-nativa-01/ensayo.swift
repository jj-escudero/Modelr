import Foundation
import MLX
import MLXFast
@testable import HunyuanPaintMLX

struct Obs {let rows:MLXArray, weights:MLXArray,neutral:MLXArray}
func loadViews(_ root:URL)throws->[Int:Obs]{
 var a=[Int:Obs]()
 for g in [32,64] {let r=try Data(contentsOf:root.appendingPathComponent("\(g)-rows.i32")).withUnsafeBytes{Array($0.bindMemory(to:Int32.self))};let w=try Data(contentsOf:root.appendingPathComponent("\(g)-pesos.f32")).withUnsafeBytes{Array($0.bindMemory(to:Float.self))}
 precondition(w.count==4*r.count);let flag=try Data(contentsOf:root.appendingPathComponent("\(g)-neutro.u8"));precondition(flag.count==r.count);a[6*g*g]=Obs(rows:MLXArray(r),weights:MLXArray(w,[r.count,4]),neutral:MLXArray(Array(flag)).reshaped([1,r.count,1]))
 };return a
}
var logged=Set<Int>()
func shifted(_ ordinary:MLXArray,_ q:MLXArray,_ k:MLXArray,_ packed:MLXArray,_ p:String,_ w:W,_ layer:String,_ heads:Int,_ hd:Int,_ scale:Float)->MLXArray{
 let l=q.dim(1),s=l/6
 guard let plan=gate[l] else{return ordinary}
 let nr=plan.rows.dim(0),n=s/4
 precondition(k.dim(0)==1 && k.dim(1)==s+3*n)
 let qq=take(q,plan.rows,axis:1)
 let vv=split(packed.reshaped([1,k.dim(1),heads,2*hd]),parts:2,axis:3)[0].reshaped([1,k.dim(1),heads*hd])
 let gray=altCED[layer]!,np0=L2D.linear(gray,w,"\(p).attn_refview.to_v"),np1=L2D.linear(gray,w,"\(p).attn_refview.processor.to_v_mr")
 let nk=L2D.linear(gray,w,"\(p).attn_refview.to_k"),npck=concatenated([np0,np1],axis:-1)
 let nv=split(npck.reshaped([1,k.dim(1),heads,2*hd]),parts:2,axis:3)[0].reshaped([1,k.dim(1),heads*hd])
 var pieces=[MLXArray]()
 for j in 0..<4 {
 let sl=(j==0 ? 0:s+(j-1)*n)..<(j==0 ? s:s+j*n)
 let color=SoftPBR.sdpaFlat(qq,k[0...,sl,0...],vv[0...,sl,0...],heads:heads,scale:scale)
 let acro=SoftPBR.sdpaFlat(qq,nk[0...,sl,0...],nv[0...,sl,0...],heads:heads,scale:scale)
 let piece=MLX.where(plan.neutral .> 0,acro-color,zeros(color.shape).asType(color.dtype))
 pieces.append(piece*plan.weights[0...,j].reshaped([1,nr,1]).asType(piece.dtype))
 }
 let diff=pieces[0]+pieces[1]+pieces[2]+pieces[3];let x=take(ordinary,plan.rows,axis:1)+diff
 let flat=ordinary.reshaped([l,heads*hd]),updated=flat.reshaped(flat.shape)
 if !logged.contains(l){let delta=x[0]-take(flat,plan.rows,axis:0);print("delta-leer-por-foto",l,sqrt(mean(delta*delta)).item(Float.self));fflush(stdout);logged.insert(l)}
 updated[plan.rows]=x[0];return updated.reshaped(ordinary.shape)
}
/// 2.1 PBR attention: 3D PoseRoPE, material self-attn (MDA), reference attn (RA, per-material V),
/// multiview attn (MA, RoPE), DINO cross-attn. Functional port of attention_pbr.py PBRTransformerBlock.
/// Base parts live under "<p>.transformer." (key match); material weights under ".processor.*_mr".
enum SoftPBR {
    /// SDPA on flat [B,L,inner]; v may carry a wider head dim (per-material concat) → [B,Lq,heads*hdv].
    static func sdpaFlat(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, heads: Int, scale: Float) -> MLXArray {
        let B = q.dim(0), Lq = q.dim(1), Lk = k.dim(1)
        let hd = q.dim(2) / heads, hdv = v.dim(2) / heads
        let qh = q.reshaped([B, Lq, heads, hd]).transposed(0, 2, 1, 3)
        let kh = k.reshaped([B, Lk, heads, hd]).transposed(0, 2, 1, 3)
        let vh = v.reshaped([B, Lk, heads, hdv]).transposed(0, 2, 1, 3)
        let o = MLXFast.scaledDotProductAttention(queries: qh, keys: kh, values: vh, scale: scale, mask: .none)
        return o.transposed(0, 2, 1, 3).reshaped([B, Lq, heads * hdv])
    }

    /// apply_rotary_emb: x [B,heads,L,hd]; cos/sin [B,L,hd].
    static func applyRotary(_ x: MLXArray, _ cos: MLXArray, _ sin: MLXArray) -> MLXArray {
        let c = cos.expandedDimensions(axis: 1), s = sin.expandedDimensions(axis: 1)
        let shp = x.shape
        let x2 = x.reshaped([shp[0], shp[1], shp[2], shp[3] / 2, 2])
        let parts = split(x2, parts: 2, axis: -1)               // real, imag (each [...,1])
        let rot = concatenated([-parts[1], parts[0]], axis: -1).reshaped(shp)
        return x * c + rot * s
    }

    /// MDA: per-material self-attn. normH [(b nPbr n), l, c]; albedo→base weights, mr→processor weights.
    static func selfAttnMaterial(_ normH: MLXArray, _ w: W, _ t: String,
                                 heads: Int, scale: Float, n: Int, nPbr: Int) -> MLXArray {
        let Bt = normH.dim(0), l = normH.dim(1), c = normH.dim(2), b = Bt / (nPbr * n)
        let xs = split(normH.reshaped([b, nPbr, n, l, c]), parts: nPbr, axis: 1)
        var outs = [MLXArray]()
        for mi in 0 ..< nPbr {
            let hs = xs[mi].reshaped([b * n, l, c])
            let base = mi == 0 ? "\(t).attn1" : "\(t).attn1.processor"
            let suf = mi == 0 ? "" : "_mr"
            let q = L2D.linear(hs, w, "\(base).to_q\(suf)")
            let k = L2D.linear(hs, w, "\(base).to_k\(suf)")
            let v = L2D.linear(hs, w, "\(base).to_v\(suf)")
            let outKey = mi == 0 ? "\(t).attn1.to_out.0" : "\(t).attn1.processor.to_out_mr.0"
            let o = L2D.linear(sdpaFlat(q, k, v, heads: heads, scale: scale), w, outKey)
            outs.append(o.reshaped([b, 1, n, l, c]))
        }
        return concatenated(outs, axis: 1).reshaped([Bt, l, c])
    }

    /// RA: query albedo ref_norm [b,(n l),c]; k/v from cond; per-material V → stack [b,nPbr,(n l),c].
    static func refAttn(_ refNorm: MLXArray, _ cond: MLXArray, _ w: W, _ p: String, _ layer:String,
                        heads: Int, dimHead: Int, scale: Float) -> MLXArray {
        let b = refNorm.dim(0)
        let q = L2D.linear(refNorm, w, "\(p).attn_refview.to_q")
        let k = L2D.linear(cond, w, "\(p).attn_refview.to_k")
        let vAlb = L2D.linear(cond, w, "\(p).attn_refview.to_v")
        let vMr = L2D.linear(cond, w, "\(p).attn_refview.processor.to_v_mr")
        let packed = concatenated([vAlb, vMr], axis: -1)
        let o: MLXArray
        if k.dim(1)>12288 && q.dim(1)>1024 {
            // Complete banks may be much wider than the production pooled bank.
            // Chunk queries, never keys: each query retains the exact softmax domain.
            var parts=[MLXArray]()
            for start in stride(from:0,to:q.dim(1),by:1024) {
                let stop=Swift.min(q.dim(1),start+1024)
                let y=sdpaFlat(q[0...,start..<stop,0...],k,packed,heads:heads,scale:scale)
                eval(y);parts.append(y)
            }
            o=concatenated(parts,axis:1)
        } else {o=sdpaFlat(q,k,packed,heads:heads,scale:scale)}
        let Lq = o.dim(1)
        let halves = split(o.reshaped([b, Lq, heads, 2 * dimHead]), parts: 2, axis: -1)
        let outAlb = L2D.linear(shifted(halves[0].reshaped([b, Lq, heads * dimHead]),q,k,packed,p,w,layer,heads,dimHead,scale), w, "\(p).attn_refview.to_out.0")
        let outMr = L2D.linear(halves[1].reshaped([b, Lq, heads * dimHead]), w, "\(p).attn_refview.processor.to_out_mr.0")
        return stacked([outAlb, outMr], axis: 1)
    }

    /// MA: multiview self-attn with 3D RoPE on q,k. mv [(b nPbr),(n l),c].
    static func mvAttn(_ mv: MLXArray, _ w: W, _ p: String, heads: Int, dimHead: Int, scale: Float,
                       cos: MLXArray?, sin: MLXArray?) -> MLXArray {
        let B = mv.dim(0), L = mv.dim(1)
        var q = L2D.linear(mv, w, "\(p).attn_multiview.to_q").reshaped([B, L, heads, dimHead]).transposed(0, 2, 1, 3)
        var k = L2D.linear(mv, w, "\(p).attn_multiview.to_k").reshaped([B, L, heads, dimHead]).transposed(0, 2, 1, 3)
        let v = L2D.linear(mv, w, "\(p).attn_multiview.to_v").reshaped([B, L, heads, dimHead]).transposed(0, 2, 1, 3)
        if let cos, let sin { q = applyRotary(q, cos, sin); k = applyRotary(k, cos, sin) }
        let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return L2D.linear(o.transposed(0, 2, 1, 3).reshaped([B, L, heads * dimHead]), w, "\(p).attn_multiview.to_out.0")
    }

    /// PBR block forward. Flags select features: main unet = all on; dual reference unet = all off
    /// (but still keyed under "<p>.transformer." — that's why the dual uses this, not basicBlock).
    static func block(_ hidden: MLXArray, _ w: W, _ p: String, heads: Int, dimHead: Int,
                      context: MLXArray?, layerName: String, xattn: XAttn,
                      useMa: Bool, useRa: Bool, useMda: Bool, useDino: Bool) -> MLXArray {
        let t = "\(p).transformer"
        let scale = Float(pow(Double(dimHead), -0.5))
        let n = xattn.numInBatch, nPbr = xattn.nPbr
        let normH = Attn.layerNorm(hidden, w, "\(t).norm1")
        var h = useMda ? (selfAttnMaterial(normH, w, t, heads: heads, scale: scale, n: n, nPbr: nPbr) + hidden)
                       : (Attn.attention(normH, w, "\(t).attn1", heads: heads, dimHead: dimHead) + hidden)
        let Bt = normH.dim(0), l = normH.dim(1), c = normH.dim(2), b = Bt / (nPbr * n)
        if xattn.mode.contains("w") { xattn.conditionEmbed[layerName] = normH.reshaped([b, n * l, c]) }
        if xattn.mode.contains("r"), useRa, let cond = xattn.conditionEmbed[layerName] {
            let refNorm0 = split(normH.reshaped([b, nPbr, n * l, c]), parts: nPbr, axis: 1)[0].reshaped([b, n * l, c])
            let ra = refAttn(refNorm0, cond, w, p, layerName, heads: heads, dimHead: dimHead, scale: scale)
            h = xattn.refScale * ra.reshaped([b, nPbr, n, l, c]).reshaped([Bt, l, c]) + h
        }
        if n > 1, useMa {
            let mv = normH.reshaped([b, nPbr, n, l, c]).reshaped([b * nPbr, n * l, c])
            let (cos, sin) = xattn.ropeByTokens[mv.dim(1)] ?? (nil, nil)
            let o = mvAttn(mv, w, p, heads: heads, dimHead: dimHead, scale: scale, cos: cos, sin: sin)
            h = xattn.mvaScale * o.reshaped([b, nPbr, n, l, c]).reshaped([Bt, l, c]) + h
        }
        let normH2 = Attn.layerNorm(h, w, "\(t).norm2")
        h = Attn.attention(normH2, w, "\(t).attn2", heads: heads, dimHead: dimHead, context: context) + h
        if useDino, let dino = xattn.dino {
            let dinoR: MLXArray
            if dino.ndim == 5 {
                // Optional explicit [batch,material,control,tokens,channels].
                precondition(Array(dino.shape.prefix(3)) == [b,nPbr,n])
                dinoR = dino.reshaped([Bt,dino.dim(3),dino.dim(4)])
            } else {
                let d0=dino.dim(0), d1=dino.dim(1), d2=dino.dim(2)
                dinoR = broadcast(dino.reshaped([d0, 1, d1, d2]), to: [d0, nPbr * n, d1, d2]).reshaped([d0 * nPbr * n, d1, d2])
            }
            let q = L2D.linear(normH2, w, "\(p).attn_dino.to_q")
            let k = L2D.linear(dinoR, w, "\(p).attn_dino.to_k")
            let v = L2D.linear(dinoR, w, "\(p).attn_dino.to_v")
            h = L2D.linear(sdpaFlat(q, k, v, heads: heads, scale: scale), w, "\(p).attn_dino.to_out.0") + h
        }
        return Attn.feedForward(Attn.layerNorm(h, w, "\(t).norm3"), w, "\(t).ff") + h
    }
}

func softTransformer(_ x: MLXArray, _ w: W, _ p: String, heads: Int, dimHead: Int,
                                     depth: Int = 1, context: MLXArray?, useMa: Bool, useRa: Bool,
                                     layerName: String?, xattn: XAttn?, pbr: Bool = false,
                                     useMda: Bool = false, useDino: Bool = false) -> MLXArray {
        let N = x.dim(0), H = x.dim(1), Wd = x.dim(2), C = x.dim(3)
        var h = L2D.groupNorm(x, w, "\(p).norm", groups: 32, eps: 1e-6).reshaped([N, H * Wd, C])
        h = L2D.linear(h, w, "\(p).proj_in")
        for d in 0 ..< depth {
            let bp = "\(p).transformer_blocks.\(d)"
            if pbr {
                h = SoftPBR.block(h, w, bp, heads: heads, dimHead: dimHead, context: context,
                              layerName: layerName ?? "", xattn: xattn!,
                              useMa: useMa, useRa: useRa, useMda: useMda, useDino: useDino)
            } else {
                h = Attn.basicBlock(h, w, bp, heads: heads, dimHead: dimHead, context: context,
                               useMa: useMa, useRa: useRa, layerName: layerName, xattn: xattn)
            }
        }
        return L2D.linear(h, w, "\(p).proj_out").reshaped([N, H, Wd, C]) + x
    }
import Foundation
import MLX

/// SD2.1 UNet2DConditionModel (NHWC) — functional port of unet.py. The base backbone the paint
/// 2.5D wrapper extends (use_ma/use_ra add reference + multiview attention; class_embedding = camera).
struct SoftUNet {
    let w: W
    let boc = [320, 640, 1280, 1280]
    let heads = [5, 10, 20, 20]
    let layersPerBlock = 2
    let groups = 32
    let useMa: Bool
    let useRa: Bool
    let useMda: Bool
    let useDino: Bool
    let hasClassEmbed: Bool
    let pbr: Bool

    // PBRWrapper alone opts both passes in. RGB and all existing callers keep the legacy value.
    var residualEpsilon: Float = 1e-6

    func residual(_ h: MLXArray, _ path: String, _ temb: MLXArray) -> MLXArray {
        L2D.resnet(h, w, path, temb: temb, groups: groups, eps: residualEpsilon)
    }

    public init(_ weights: W, useMa: Bool = false, useRa: Bool = false,
                useMda: Bool = false, useDino: Bool = false,
                hasClassEmbed: Bool = false, pbr: Bool = false) {
        self.w = weights; self.useMa = useMa; self.useRa = useRa
        self.useMda = useMda; self.useDino = useDino
        self.hasClassEmbed = hasClassEmbed; self.pbr = pbr
    }

    public func callAsFunction(_ sample: MLXArray, _ timestep: MLXArray, _ ctx: MLXArray,
                               classLabels: MLXArray? = nil, xattn: XAttn? = nil) -> MLXArray {
        let tEmb = Attn.timestepEmbedding(timestep, dim: boc[0])
        var temb = L2D.linear(L2D.silu(L2D.linear(tEmb, w, "time_embedding.linear_1")), w, "time_embedding.linear_2")
        if hasClassEmbed, let cl = classLabels {
            temb = temb + take(w.a("class_embedding.weight"), cl, axis: 0)
        }

        var h = L2D.conv(sample, w, "conv_in")
        var res = [h]
        for i in 0 ..< boc.count {
            let bp = "down_blocks.\(i)", isCross = i < boc.count - 1
            for l in 0 ..< layersPerBlock {
                h = residual(h, "\(bp).resnets.\(l)", temb)
                if isCross {
                    h = softTransformer(h, w, "\(bp).attentions.\(l)", heads: heads[i], dimHead: boc[i] / heads[i],
                                           context: ctx, useMa: useMa, useRa: useRa,
                                           layerName: "down_\(i)_\(l)_0", xattn: xattn, pbr: pbr, useMda: useMda, useDino: useDino)
                }
                res.append(h)
            }
            if i != boc.count - 1 {
                h = L2D.downsample(h, w, "\(bp).downsamplers.0", padding: 1); res.append(h)
            }
        }

        h = residual(h, "mid_block.resnets.0", temb)
        h = softTransformer(h, w, "mid_block.attentions.0", heads: heads.last!, dimHead: boc.last! / heads.last!,
                               context: ctx, useMa: useMa, useRa: useRa, layerName: "mid_0_0", xattn: xattn, pbr: pbr, useMda: useMda, useDino: useDino)
        h = residual(h, "mid_block.resnets.1", temb)

        let revBoc = Array(boc.reversed()), revHeads = Array(heads.reversed())
        for i in 0 ..< revBoc.count {
            let bp = "up_blocks.\(i)", isCross = i != 0
            for l in 0 ..< (layersPerBlock + 1) {
                h = concatenated([h, res.removeLast()], axis: -1)
                h = residual(h, "\(bp).resnets.\(l)", temb)
                if isCross {
                    h = softTransformer(h, w, "\(bp).attentions.\(l)", heads: revHeads[i], dimHead: revBoc[i] / revHeads[i],
                                           context: ctx, useMa: useMa, useRa: useRa,
                                           layerName: "up_\(i)_\(l)_0", xattn: xattn, pbr: pbr, useMda: useMda, useDino: useDino)
                }
            }
            if i != revBoc.count - 1 { h = L2D.upsample(h, w, "\(bp).upsamplers.0") }
        }
        return L2D.conv(L2D.silu(L2D.groupNorm(h, w, "conv_norm_out", groups: groups, eps: 1e-5)), w, "conv_out")
    }
}

extension PBRWrapper {func softPredict(_ sample: MLXArray, _ t: MLXArray, normalLat: MLXArray, positionLat: MLXArray,
                        ced: [String: MLXArray]?, dino: MLXArray, rope: [Int: (MLXArray, MLXArray)],
                        mvaScale: Float, refScale: Float) -> MLXArray {
        let B = sample.dim(0), Np = sample.dim(1), Ng = sample.dim(2), H = sample.dim(3), Wd = sample.dim(4)
        let nrep = broadcast(normalLat.expandedDimensions(axis: 1), to: [B, Np, Ng, H, Wd, 4])
        let prep = broadcast(positionLat.expandedDimensions(axis: 1), to: [B, Np, Ng, H, Wd, 4])
        let s = concatenated([sample, nrep, prep], axis: -1).reshaped([B * Np * Ng, H, Wd, 12])
        let alb = w.a("learned_text_clip_albedo"), mr = w.a("learned_text_clip_mr")
        var ehs = stacked([alb, mr], axis: 0).expandedDimensions(axis: 0)        // [1,2,77,1024]
        ehs = broadcast(ehs.expandedDimensions(axis: 2), to: [B, Np, Ng, 77, 1024]).reshaped([B * Np * Ng, 77, 1024])
        let xa = XAttn(mode: "r", numInBatch: Ng, conditionEmbed: ced ?? [:], refScale: refScale,
                       mvaScale: mvaScale, nPbr: Np, dino: dino, ropeByTokens: rope)

        let unet = SoftUNet(w,useMa:true,useRa:true,useMda:true,useDino:true,pbr:true)
        let out = unet(s, t, ehs, xattn: xa)
        return out.reshaped([B, Np, Ng, H, Wd, 4])
    }
}
import Foundation
import CryptoKit
import MLX
import MLXRandom
@testable import HunyuanPaintMLX
let a=CommandLine.arguments,root=URL(fileURLWithPath:a[1]),cap=URL(fileURLWithPath:a[2]),weights=a[3]
let keys=["front","left","back","right","top","bottom"], sf:Float=0.18215
func sig(_ x:MLXArray)->String{x.asArray(Float.self).withUnsafeBytes{SHA256.hash(data:Data($0)).map{String(format:"%02x",$0)}.joined()}}
func raw(_ f:URL)throws->MLXArray{let d=try Data(contentsOf:f);precondition(d.count==512*512*3*4);return MLXArray(d.withUnsafeBytes{Array($0.bindMemory(to:Float.self))},[512,512,3])}
let vae=PaintVAE(W(try Weights.loadTorch("\(weights)/hunyuan3d-paint-v2-0/vae/diffusion_pytorch_model.safetensors",renames:[(".to_out.0.",".to_out.")])))
let (mainW,dualW)=Weights.splitPBR(try Weights.loadTorch("\(weights)/hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.safetensors"))
let wrap=PBRWrapper(main:mainW,dual:dualW,nPbr:2),dino=Dinov2(W(try Weights.loadTorch("\(weights)/dinov2-giant/model.safetensors")))
func enc(_ imgs:[MLXArray])->MLXArray{vae.encodeMean(stacked(imgs)*2-1)*sf}
let nl=enc(try keys.map{try raw(cap.appendingPathComponent($0+"-n.f32"))}).expandedDimensions(axis:0),pos=try keys.map{try raw(cap.appendingPathComponent($0+"-p.f32"))},pl=enc(pos).expandedDimensions(axis:0),pm=stacked(pos).expandedDimensions(axis:0)
let front=cap.appendingPathComponent("front.png").path,paths=Dictionary(uniqueKeysWithValues:keys.prefix(4).dropFirst().map{($0,cap.appendingPathComponent($0+".png").path)})
let rl=PBRWrapper.referenceLatents(front:front,additional:paths,size:512,encode:enc),ds=dino(imagenetNorm(prepRGB(front,518)).expandedDimensions(axis:0))
eval(nl,pl,rl,ds);let (ced,dt,rope)=wrap.prepare(refLat:rl,dinoHidden:ds,posmap:pm,H:64,nGen:6);let dz=zeros(dt.shape)

// Only source colour is ablated. Learned reference text, VAE, dual UNet and per-guide pooling are native.
let coeff=MLXArray([Float(0.2126),Float(0.7152),Float(0.0722)]);var greyLat=[MLXArray]()
for key in keys.prefix(4){
 let image=prepRGB(cap.appendingPathComponent(key+".png").path,512),y=sum(image*coeff,axis:2,keepDims:true)
 let zg=enc([broadcast(y,to:image.shape)]);eval(zg);greyLat.append(zg)
}
let (altCED,_,_)=wrap.prepare(refLat:concatenated(greyLat,axis:0).expandedDimensions(axis:0),dinoHidden:ds,posmap:pm,H:64,nGen:6)
let trace=try JSONSerialization.jsonObject(with:Data(contentsOf:cap.appendingPathComponent("native-start.json"))) as! [String:Any]
let gate=try loadViews(root)
let (ss,ts)=uniPCSchedule(10);MLXRandom.seed(UInt64(trace["seed"] as! String)!);var lat=MLXRandom.normal([1,2,6,64,64,4]);eval(lat)
precondition(sig(lat)==trace["noiseSHA256"] as! String)
let start=lat
for arm in ["diferencia"] {
lat=start
let sched=UniPCScheduler(sigmas:ss,timesteps:ts)
for t in ts{
 let tt=MLXArray(Array(repeating:Float(t),count:12))
 let vc=wrap.softPredict(lat,tt,normalLat:nl,positionLat:pl,ced:ced,dino:dt,rope:rope,mvaScale:1,refScale:1),vu=wrap.predict(lat,tt,normalLat:nl,positionLat:pl,ced:nil,dino:dz,rope:rope,mvaScale:1,refScale:0)
 lat=sched.step(vu+3*(vc-vu),t,lat);eval(lat);MLX.Memory.clearCache();print(arm,t);fflush(stdout)
}
for c in 0..<2{let img=clip((vae.decode(lat[0,c]/sf)+1)/2,min:0,max:1)
 let data=pngData(concatenated((0..<6).map{img[$0]},axis:1))!;let tag=c==0 ? "color":"mr";try data.write(to:root.appendingPathComponent(arm+"-"+tag+".png"),options:.withoutOverwriting);if arm=="control" {let expected=try Data(contentsOf:cap.deletingLastPathComponent().appendingPathComponent("decoder-"+tag+".png"));precondition(expected==data,"El control no reproduce "+tag)} }
}
