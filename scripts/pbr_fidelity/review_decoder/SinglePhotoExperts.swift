import Foundation
import MLX

/// Spatial weights over *complete single-reference UNet predictions*, not over
/// keys inside an attention block. A null row leaves native conditioning intact.
struct SinglePhotoExperts {
    struct Plan: Decodable {
        let schema:Int, views,guides:[String],inputsSHA256,meshSHA256,weightsSHA256:String
        let guideSHA256,registeredSHA256:[String:String],controls:[String:[String]]
    }
    struct Inputs:Decodable {let guideViews:[String],parentSHA256,guideSHA256:[String:String]}
    let weights:[MLXArray],active:Int,sha:String,donorIndices:[Int]
    init(dir:URL,cap:URL,prior:URL,views:[String],guides:[String],permuted:Bool)throws {
        func data(_ u:URL)throws->Data{try Data(contentsOf:u)}
        func bad()->NSError{NSError(domain:"SinglePhotoExperts",code:1,userInfo:[NSLocalizedDescriptionKey:"Invalid expert weights, parent binding or registered inputs"])}
        let bytes=try data(dir.appendingPathComponent("plan.json")),p=try JSONDecoder().decode(Plan.self,from:bytes)
        let input=try data(cap.deletingLastPathComponent().appendingPathComponent("inputs.json")),m=try JSONDecoder().decode(Inputs.self,from:input)
        guard prior.standardizedFileURL.path==cap.deletingLastPathComponent().appendingPathComponent("prior").standardizedFileURL.path,p.schema==1,p.views==views,p.guides==guides,guides==m.guideViews,p.inputsSHA256==PhysicalEditDomain.digest(input),p.meshSHA256==m.parentSHA256["mesh.tmesh"],p.guideSHA256==m.guideSHA256 else{throw bad()}
        for k in guides {guard try PhysicalEditDomain.digest(data(cap.appendingPathComponent(k+".png")))==p.registeredSHA256[k] else{throw bad()}}
        for k in views {guard try ["p","n"].map({try PhysicalEditDomain.digest(data(cap.appendingPathComponent(k+"-"+$0+".f32")))})==p.controls[k] else{throw bad()}}
        let w=try data(dir.appendingPathComponent("weights.f32")),g=guides.count,n=views.count*64*64
        guard g>=2,w.count==n*g*4,PhysicalEditDomain.digest(w)==p.weightsSHA256 else{throw bad()}
        let v=w.withUnsafeBytes{Array($0.bindMemory(to:Float.self))}
        var used=0
        for i in 0..<n {
            var s:Float=0,nz=0
            for j in 0..<g {let a=v[i*g+j];guard a.isFinite,a>=0,a<=1 else{throw bad()};s+=a;if a>0 {nz+=1}}
            guard nz==0 || (nz>=2 && abs(s-1)<0.00002) else{throw bad()}
            if nz>0 {used+=1}
        }
        guard used>0,used<n else{throw bad()}
        active=used;sha=PhysicalEditDomain.digest(bytes)
        donorIndices=(0..<g).map{permuted ? ($0+1)%g : $0}
        weights=(0..<g).map{j in MLXArray((0..<n).map{v[$0*g+j]},[1,6,64,64,1])}
    }
}
