import Foundation
import CryptoKit
import MLX

/// An immutable parent trajectory in the complement of the physically observed
/// albedo edit region. MR has an empty edit region. Use the same original noise
/// at every sigma, not independently resampled noise on protected pixels.
struct PhysicalEditDomain {
    struct Plan: Decodable {
        let schema, size, writable:Int
        let controls:[String:[String]], prior,priorMR,registeredPhotos,payload:[String:String]
    }
    let mask:MLXArray
    let writable:Int
    let planHash:String
    static func digest(_ d:Data)->String {SHA256.hash(data:d).map{String(format:"%02x",$0)}.joined()}
    init(dir:URL,cap:URL,prior:URL,keys:[String],guides:[String])throws {
        func bad(_ s:String)->NSError {NSError(domain:"PhysicalEditDomain",code:1,userInfo:[NSLocalizedDescriptionKey:s])}
        func hash(_ f:URL)throws->String{Self.digest(try Data(contentsOf:f))}
        let data=try Data(contentsOf:dir.appendingPathComponent("plan.json"))
        let p=try JSONDecoder().decode(Plan.self,from:data)
        guard p.schema==1,p.size==2048,(1..<p.size*p.size).contains(p.writable),Set(p.registeredPhotos.keys)==Set(guides) else {throw bad("Unexpected domain or registered guide set")}
        let idx=try Data(contentsOf:dir.appendingPathComponent("atlas.i32"))
        guard idx.count==4*p.writable,Self.digest(idx)==p.payload["atlas.i32"] else {throw bad("Invalid UV domain")}
        let indices=idx.withUnsafeBytes{Array($0.bindMemory(to:Int32.self))}
        guard indices[0]>=0, indices.last!<Int32(p.size*p.size), zip(indices,indices.dropFirst()).allSatisfy({$0<$1}) else {throw bad("UV indices must be sorted/unique")}
        for k in guides {guard try hash(cap.appendingPathComponent(k+".png"))==p.registeredPhotos[k] else {throw bad("Stale registered photograph")}}
        var values=[Float]()
        for k in keys {
            let ids=try ["p","n"].map{try hash(cap.appendingPathComponent(k+"-"+$0+".f32"))}
            guard p.controls[k]==ids, try hash(prior.appendingPathComponent(k+"-albedo.png"))==p.prior[k],try hash(prior.appendingPathComponent(k+"-mr.png"))==p.priorMR[k] else {throw bad("Stale parent prior/control")}
            let name=k+".f32",d=try Data(contentsOf:dir.appendingPathComponent(name))
            guard d.count==64*64*4, Self.digest(d)==p.payload[name] else {throw bad("Damaged domain mask")}
            let v=d.withUnsafeBytes{Array($0.bindMemory(to:Float.self))}
            guard v.allSatisfy({$0==0 || $0==0.5 || $0==1}) else {throw bad("Invalid mask weight")}
            values+=v
        }
        guard values.contains(1),values.contains(0) else {throw bad("Domain must select and protect distinct regions")}
        let a=MLXArray(values,[6,64,64,1]);mask=stacked([a,zeros(a.shape)],axis:0).expandedDimensions(axis:0)
        writable=p.writable;planHash=Self.digest(data)
    }
    static func constrain(_ proposal:MLXArray, clean:MLXArray, noise:MLXArray,sigma:Float,mask:MLXArray)->MLXArray {
        let a:Float=1/sqrt(1+sigma*sigma)
        let anchor=sigma==0 ? clean : a*clean+(a*sigma)*noise
        return MLX.where(mask .== 0,anchor,MLX.where(mask .== 1,proposal,anchor+mask*(proposal-anchor)))
    }
}
