import Foundation
import CryptoKit
import MLX
@testable import HunyuanPaintMLX

/// Read-only physical observations of the current material, not photograph RGB.
/// Conditions predicted clean *albedo deviations from its own VAE baseline*.
struct PhysicalLatentFeedback {
    struct Evidence: Decodable {
        let schema:Int, controls:[String:[String]], prior:[String:String],priorMR:[String:String]
        let payload,registeredPhotos:[String:String]
    }
    struct Tile {
        let view:Int, y:Int, x:Int, weight:MLXArray, delta:MLXArray, latentMask:MLXArray
    }
    let tiles:[Tile]
    init(tiles:[Tile]) { self.tiles=tiles }
    init(dir:URL,cap:URL,prior:URL,keys:[String],guides:[String]) throws {
        func bad(_ s:String)->NSError {NSError(domain:"PhysicalLatentFeedback",code:1,userInfo:[NSLocalizedDescriptionKey:s])}
        func digest(_ d:Data)->String {SHA256.hash(data:d).map{String(format:"%02x",$0)}.joined()}
        func hash(_ url:URL)throws->String {digest(try Data(contentsOf:url))}
        let e=try JSONDecoder().decode(Evidence.self,from:Data(contentsOf:dir.appendingPathComponent("plan.json")))
        guard e.schema == 1,Set(e.controls.keys)==Set(keys), Set(e.prior.keys)==Set(keys),Set(e.registeredPhotos.keys)==Set(guides) else {throw bad("Unexpected physical controls")}
        for name in guides {guard try hash(cap.appendingPathComponent(name+".png"))==e.registeredPhotos[name] else {throw bad("Guide changed")}}
        var result=[Tile]()
        for (i,key) in keys.enumerated() {
            let ids=try ["p","n"].map{try hash(cap.appendingPathComponent(key+"-"+$0+".f32"))}
            guard ids==e.controls[key],try hash(prior.appendingPathComponent(key+"-albedo.png"))==e.prior[key],try hash(prior.appendingPathComponent(key+"-mr.png"))==e.priorMR[key] else {throw bad("Feedback belongs to a different geometry or parent")}
            func values(_ kind:String,_ n:Int)throws->[Float]{
                let name=key+"-"+kind+".f32";let data=try Data(contentsOf:dir.appendingPathComponent(name))
                guard data.count==n*4,digest(data)==e.payload[name] else {throw bad("Invalid or changed feedback array")}
                return data.withUnsafeBytes{Array($0.bindMemory(to:Float.self))}
            }
            let w=try values("weight",512*512),d=try values("delta",512*512*3)
            guard w.allSatisfy({$0.isFinite && $0>=0 && $0<=1}),d.allSatisfy({$0.isFinite && abs($0)<=12.001/255}) else {throw bad("Invalid physical constraints")}
            // One fixed-size context per camera: choose by geometric evidence mass
            // times required correction, never by anatomical coordinates or QA.
            var best:Float=0,by=0,bx=0
            for y in stride(from:0,through:384,by:64){for x in stride(from:0,through:384,by:64){
                var value:Float=0, mass:Float=0
                for yy in y+16..<y+112 {for xx in x+16..<x+112 {let j=yy*512+xx
                    value += w[j]*(abs(d[j*3])+abs(d[j*3+1])+abs(d[j*3+2]));mass += w[j]
                }}
                if mass>=16 && value>best {best=value;by=y;bx=x}
            }}
            if best==0 {continue}
            var ww=[Float](repeating:0,count:128*128),dd=[Float](repeating:0,count:128*128*3),mask=[Float](repeating:0,count:256)
            for y in 16..<112 {for x in 16..<112 {let j=(by+y)*512+bx+x,h=y*128+x
                ww[h]=w[j];for c in 0..<3 {dd[3*h+c]=d[3*j+c]}
                mask[(y/8)*16+x/8]+=w[j]/64
            }}
            result.append(Tile(view:i,y:by/8,x:bx/8,weight:MLXArray(ww,[1,128,128,1]),delta:MLXArray(dd,[1,128,128,3]),latentMask:MLXArray(mask.map{min(1,2*$0)},[1,16,16,1])))
        }
        guard !result.isEmpty else {throw bad("No mutually supported pigment observations")}
        tiles=result
    }
    func update(_ velocity:MLXArray, sample:MLXArray, clean:MLXArray, sigma:Float, vae:PaintVAE, step:Int, trace:inout [[String:Any]])->MLXArray {
        let a:Float=1/sqrt(1+sigma*sigma), s=a*sigma, sf:Float=0.18215
        precondition(sample.shape==[1,2,6,64,64,4] && s>0)
        let x0=a*sample-s*velocity;eval(velocity,x0);MLX.Memory.clearCache()
        var offsets=[Float](repeating:0,count:6*64*64*4)
        func decode(_ z:MLXArray)->MLXArray {(vae.decode(z/sf)+1)*0.5}
        for tile in tiles {
            let y=tile.y,x=tile.x,k=tile.view
            let parent=clean[0,0,k,y..<y+16,x..<x+16,0...].expandedDimensions(axis:0)
            let z=x0[0,0,k,y..<y+16,x..<x+16,0...].expandedDimensions(axis:0)
            let target=decode(parent)+tile.delta, denom=3*sum(tile.weight)
            eval(z,target,denom)
            let loss:(MLXArray)->MLXArray={ v in
                let r=decode(v)-target
                return sum((sqrt(r*r+0.0000154)-0.003924)*tile.weight)/denom
            }
            let before=loss(z).item(Float.self)
            let raw=grad(loss)(z)*tile.latentMask
            let rms=sqrt(sum(raw*raw)/(4*maximum(sum(tile.latentMask),MLXArray(Float(1)))))
            let dir=clip(raw/(rms+0.000001),min:-1,max:1)*tile.latentMask
            eval(dir)
            var gain:Float=0,taken:Float=0
            for eta:Float in [0.04,0.02,0.01] {
                let after=loss(z-eta*dir).item(Float.self)
                if after.isFinite && after+0.00001<before {
                    let off=(eta/s*dir).asArray(Float.self)
                    for dy in 0..<16 {for dx in 0..<16 {let dst=((k*64+y+dy)*64+x+dx)*4,src=(dy*16+dx)*4
                        for c in 0..<4 {offsets[dst+c]=off[src+c]}
                    }}
                    taken=eta;gain=before-after;break
                }
            }
            trace.append(["step":step,"view":k,"latentY":y,"latentX":x,"lossBefore":before,"lossReduction":gain,"acceptedStep":taken])
        }
        let alb=MLXArray(offsets,[6,64,64,4])
        return stacked([velocity[0,0]+alb,velocity[0,1]],axis:0).expandedDimensions(axis:0)
    }
}
