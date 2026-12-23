import Foundation
import MLX
import CryptoKit

/// Per-job repair. View maps come from the actual control renderer; UV maps always
/// come from the export target, even when the controls were generated on a dense mesh.
public struct PBRSurfaceRepair {
    public let work: URL
    public let worker: (String) throws -> Void
    public let traceInitialConditioning: Bool
    public init(work: URL, traceInitialConditioning: Bool = false, worker: @escaping (String) throws -> Void) {
        self.work = work; self.worker = worker; self.traceInitialConditioning=traceInitialConditioning
    }
    /// Optional research capture *before* denoising; never changes the
    /// controls, RNG state or atlas. A receipt binds every raw guide and the
    /// exact Gaussian used by this native Shape generation.
    func captureStart(_ normals:[MLXArray],_ positions:[MLXArray],_ noise:MLXArray,
                      _ front:String,_ photos:[String:String],_ seed:UInt64) throws {
        guard traceInitialConditioning else{return}
        let keys=["front","left","back","right","top","bottom"]
        guard normals.count==6,positions.count==6,noise.shape==[1,2,6,64,64,4] else{throw CocoaError(.coderInvalidValue)}
        let root=work.appendingPathComponent("initial-conditioning")
        try FileManager.default.createDirectory(at:root,withIntermediateDirectories:false)
        func digest(_ d:Data)->String {SHA256.hash(data:d).map{String(format:"%02x",$0)}.joined()}
        var files=[String:String]()
        func put(_ d:Data,_ name:String)throws {try d.write(to:root.appendingPathComponent(name),options:.withoutOverwriting);files[name]=digest(d)}
        for (i,key) in keys.enumerated(){
            for (suffix,a) in [("-p.f32",positions[i]),("-n.f32",normals[i])] {
                guard a.shape==[512,512,3] else {throw CocoaError(.coderInvalidValue)}
                try a.asArray(Float.self).withUnsafeBytes{try put(Data($0),key+suffix)}
            }
            if let file=(key=="front" ? front : photos[key]) {try put(Data(contentsOf:URL(fileURLWithPath:file)),key+".png")}
        }
        let noiseSHA=noise.asArray(Float.self).withUnsafeBytes{digest(Data($0))}
        let report:[String:Any]=["schema":1,"seed":String(seed),"files":files,"noiseSHA256":noiseSHA,"views":keys]
        try JSONSerialization.data(withJSONObject:report,options:[.sortedKeys,.prettyPrinted]).write(to:root.appendingPathComponent("native-start.json"),options:.withoutOverwriting)
    }
    func write<T>(_ data:[T], _ name:String) throws {
        try data.withUnsafeBytes { try Data($0).write(to:work.appendingPathComponent(name)) }
    }
    func writeImage(_ image:MLXArray,_ name:String) throws {
        guard let png=pngData(image) else { throw CocoaError(.fileWriteUnknown) }
        try png.write(to:work.appendingPathComponent(name))
    }
    func readImage(_ name:String,_ size:Int) throws -> MLXArray {
        let path=work.appendingPathComponent(name).path
        guard FileManager.default.isReadableFile(atPath:path) else { throw CocoaError(.fileReadNoSuchFile) }
        return prepRGB(path,size)
    }
    func correct(_ views:[MLXArray],_ source:MeshRender,_ e:[Float],_ a:[Float],_ cancelled:()->Bool) throws -> [MLXArray] {
        let faces=MLXArray(source.posIdx,[source.faceCount,3])
        for i in views.indices {
            if cancelled() {throw CancellationError()}
            let n=views[i].dim(0), (cam,pc)=source.project(source.vtxPos,e[i],a[i])
            let (fi,ba)=SwiftRaster.rasterize(pc,faces,n)
            let geo=[SwiftRaster.interpolate(source.vtxPos,fi,ba,faces),SwiftRaster.interpolate(source.worldVN,fi,ba,faces),
                     SwiftRaster.interpolate(cam[0...,2..<3],fi,ba,faces),(fi .> 0).asType(.float32).reshaped([n,n,1])]
            try write(concatenated(geo,axis:2).asArray(Float.self),"view\(i).bin")
            try writeImage(views[i],"original\(i).png")
        }
        try worker("views")
        return try views.indices.map { i in
            let n=views[i].dim(0)
            // Preserve the model's unquantized output wherever the CPU pass made no edit.
            let delta=try readImage("corrected\(i).png",n)-readImage("original\(i).png",n)
            return clip(views[i]+delta,min:0,max:1)
        }
    }
    func finish(_ target:MeshRender,_ original:MLXArray,_ repaired:MLXArray,_ covered:MLXArray,
                _ cancelled:()->Bool) throws -> MLXArray {
        let n=original.dim(0)
        let (p,norm,surface)=target.uvRasterize(n)
        let ids=surface.asArray(Bool.self).enumerated().compactMap{$0.element ? Int32($0.offset) : nil}
        try write(ids,"index.bin")
        let receiverIDs = MLXArray(ids)
        try write(target.repairFaceOwners(n, receivers: receiverIDs).asArray(Int32.self), "uv-owner.i32")
        for (name,field) in [("pos",p),("nrm",norm)] {
            if cancelled(){throw CancellationError()}
            try write(take(field.reshaped([-1,3]),receiverIDs,axis:0).asArray(Float.self),name+".bin")
        }
        try write(covered.asType(.uint8).asArray(UInt8.self),"coverage.bin")
        for (i,map) in [original,repaired].enumerated() {
            if cancelled(){throw CancellationError()}
            try writeImage(MeshRender.inpaint(map,covered),"bake\(i).png")
        }
        try worker("atlas")
        return try readImage("candidate.png",n)
    }
}
