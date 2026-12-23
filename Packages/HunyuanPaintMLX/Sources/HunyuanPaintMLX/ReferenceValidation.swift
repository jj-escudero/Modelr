import Foundation
import MLX

/// Closed-loop check on the finished albedo, not on shaded PBR screenshots.
enum ReferenceValidation {
    static func run(atlas: MLXArray, target: MeshRender, dense: MeshRender?,
                    colors: [MLXArray], masks: [MLXArray], elevations: [Float], angles: [Float],
                    seen: MLXArray, strength: Float, isCancelled: () -> Bool,
                    report: (String) -> Void) throws -> MLXArray {
        let size=atlas.dim(0), res=min(768,size), input=colors[0].dim(0)
        let axis=MLXArray((0..<res).map { Int32((Float($0)*Float(input-1)/Float(res-1)).rounded()) })
        func resize(_ image: MLXArray) -> MLXArray { take(take(image,axis,axis:0),axis,axis:1) }
        struct View {
            let reference, mask, residual: MLXArray
            let sample: (MLXArray)->MLXArray
            let before, count: Float
        }
        var views=[View]()
        func error(_ diff: MLXArray,_ mask: MLXArray,_ count: Float) -> Float {
            sum(abs(diff)*mask).item(Float.self) / max(1,3*count)
        }
        for i in colors.indices {
            if isCancelled() { throw CancellationError() }
            let lookup=target.texturedView(elevations[i],angles[i],res,atlasSize:size,includeSurface:dense != nil)
            let comparable: MLXArray
            if let dense, let surface = lookup.surface {
                comparable = target.referenceVisibility(surface, from:dense, elevation:elevations[i], azimuth:angles[i])
            } else { comparable = lookup.mask }
            let ref=resize(colors[i]), mask=(comparable .&& (resize(masks[i]) .> 0.98)).asType(.float32)
            let diff=ref-lookup.sample(atlas), count=sum(mask).item(Float.self)
            let before=error(diff,mask,count)
            // Bound the update: disagreement at a logo edge is not permission to repaint the material.
            let delta=clip(diff,min:-0.12,max:0.12)*mask
            eval(ref,mask,delta)
            views.append(View(reference:ref,mask:mask,residual:delta,sample:lookup.sample,before:before,count:count))
        }
        let usable=views.filter { $0.count>0 }
        guard !usable.isEmpty else { report("Validation: no comparable foreground; kept original bake"); return atlas }
        guard usable.contains(where: { $0.before > 1/255.0 }) else {
            report("Validation passed · no correction needed"); return atlas
        }
        if isCancelled() { throw CancellationError() }
        let (deltas,valid)=target.bakeMulti([views.map(\.residual)],elevations,angles,textureSize:size,
            eps:0.025,viewMasks:views.map(\.mask),sourceRenderer:dense,dominantView:true)
        let allow=(seen .&& valid).reshaped([size,size,1])
        let candidate=MLX.where(allow,clip(atlas+deltas[0]*(0.5*strength),min:0,max:1),atlas)
        eval(candidate)
        var gain:Float=0
        for v in usable {
            if isCancelled() { throw CancellationError() }
            let after=error(v.reference-v.sample(candidate),v.mask,v.count)
            guard after.isFinite, after <= v.before+0.00001 else {
                report("Validation: a view regressed · kept original bake"); return atlas
            }
            gain += v.before-after
        }
        let accept=gain/Float(usable.count)>0.00001
        report(accept ? "Validation passed · corrected visible albedo" : "Validation passed · kept original bake")
        return accept ? candidate : atlas
    }
}
