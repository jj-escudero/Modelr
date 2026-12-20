import Foundation
import MLX

/// Per-job repair. View maps come from the actual control renderer; UV maps always
/// come from the export target, even when the controls were generated on a dense mesh.
public struct PBRSurfaceRepair {
    public let work: URL
    public let worker: (String) throws -> Void
    public init(work: URL, worker: @escaping (String) throws -> Void) {
        self.work = work; self.worker = worker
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
        for (name,field) in [("pos",p),("nrm",norm)] {
            if cancelled(){throw CancellationError()}
            try write(take(field.reshaped([-1,3]),MLXArray(ids),axis:0).asArray(Float.self),name+".bin")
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
