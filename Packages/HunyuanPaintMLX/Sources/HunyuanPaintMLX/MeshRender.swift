import Foundation
import MLX

/// Mesh renderer — Swift port of mesh_render.py (cr-faithful rasterizer, AA off, NHWC).
/// Cameras + normalize in Swift Float; vertex transforms + bake in MLX; rasterize via SwiftRaster.
public final class MeshRender {
    let cameraDistance: Float
    let orthoScale: Float
    let scaleFactor: Float

    public private(set) var vtxPos: MLXArray = MLXArray([Float]())   // [V,3] normalized
    var posIdx: [Int32] = []                                          // [F*3]
    var faceCount = 0
    var vCount = 0
    var vtxUv: MLXArray = MLXArray([Float]())                         // [V,2] (v-flipped)
    var worldVN: MLXArray = MLXArray([Float]())                       // [V,3]
    private var projM: [Float]                                        // 4x4 row-major
    private var faceArr: MLXArray = MLXArray([Int32]())
    private var meshCenter: [Float] = [0, 0, 0]
    private var meshScale: Float = 1               // [F,3]

    public init(cameraDistance: Float = 1.45, orthoScale: Float = 1.2, scaleFactor: Float = 1.15) {
        self.cameraDistance = cameraDistance; self.orthoScale = orthoScale; self.scaleFactor = scaleFactor
        self.projM = MeshRender.orthoProj(scale: orthoScale)
    }

    // ---- camera matrices (computed in Double, cast to Float — matches numpy float64→float32) ----
    static func orthoProj(scale: Float, near: Double = 0, far: Double = 2) -> [Float] {
        let s = Double(scale)
        let l = -s*0.5, r = s*0.5, b = -s*0.5, t = s*0.5
        var m = [Double](repeating: 0, count: 16); m[15] = 1
        m[0] = 2/(r-l); m[5] = 2/(t-b); m[10] = -2/(far-near)
        m[3] = -(r+l)/(r-l); m[7] = -(t+b)/(t-b); m[11] = -(far+near)/(far-near)
        return m.map { Float($0) }
    }
    static func mvMatrix(elev: Float, azim: Float, dist: Float) -> [Float] {
        let e = -Double(elev), a = Double(azim) + 90, d = Double(dist)
        let er = e * .pi/180, ar = a * .pi/180
        let cam = [d*cos(er)*cos(ar), d*cos(er)*sin(ar), d*sin(er)]
        var lookat = [-cam[0], -cam[1], -cam[2]]
        let ln = norm(lookat); lookat = lookat.map { $0/ln }
        var up = [0.0, 0.0, 1.0]
        var right = cross(lookat, up); let rn = norm(right); right = right.map { $0/rn }
        up = cross(right, lookat); let un = norm(up); up = up.map { $0/un }
        let nl = [-lookat[0], -lookat[1], -lookat[2]]
        var w = [Double](repeating: 0, count: 16); w[15] = 1
        let rows = [right, up, nl]
        for i in 0..<3 {
            w[i*4+0] = rows[i][0]; w[i*4+1] = rows[i][1]; w[i*4+2] = rows[i][2]
            w[i*4+3] = -(rows[i][0]*cam[0] + rows[i][1]*cam[1] + rows[i][2]*cam[2])
        }
        return w.map { Float($0) }
    }
    static func cross(_ a: [Double], _ b: [Double]) -> [Double] {
        [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
    }
    static func norm(_ a: [Double]) -> Double { (a[0]*a[0]+a[1]*a[1]+a[2]*a[2]).squareRoot() }

    // ---- mesh setup ----
    public func loadMesh(_ vertices: [Float], _ faces: [UInt32], normalizedLike source: MeshRender? = nil) {
        cachedUV = nil
        vCount = vertices.count / 3; faceCount = faces.count / 3
        var v = vertices
        for i in 0..<vCount {                                   // flip X,Y ; swap Y,Z
            let x = -v[i*3+0], y = -v[i*3+1], z = v[i*3+2]
            v[i*3+0] = x; v[i*3+1] = z; v[i*3+2] = y
        }
        var mn = [Float](repeating: .greatestFiniteMagnitude, count: 3)
        var mx_ = [Float](repeating: -.greatestFiniteMagnitude, count: 3)
        for i in 0..<vCount { for k in 0..<3 { mn[k] = min(mn[k], v[i*3+k]); mx_[k] = max(mx_[k], v[i*3+k]) } }
        let ctr = [(mn[0]+mx_[0])/2, (mn[1]+mx_[1])/2, (mn[2]+mx_[2])/2]
        var maxr: Float = 0
        for i in 0..<vCount {
            let d = ((v[i*3]-ctr[0])*(v[i*3]-ctr[0]) + (v[i*3+1]-ctr[1])*(v[i*3+1]-ctr[1]) + (v[i*3+2]-ctr[2])*(v[i*3+2]-ctr[2])).squareRoot()
            maxr = max(maxr, d)
        }
        meshCenter = source?.meshCenter ?? ctr
        meshScale = source?.meshScale ?? (scaleFactor / max(maxr * 2.0, 1e-8))
        for i in 0..<vCount { for k in 0..<3 { v[i*3+k] = (v[i*3+k]-meshCenter[k]) * meshScale } }
        vtxPos = MLXArray(v, [vCount, 3])
        posIdx = faces.map { Int32($0) }
        faceArr = MLXArray(posIdx, [faceCount, 3])
        worldVN = MeshRender.meanVertexNormals(v, posIdx, vCount, faceCount)
    }

    private var cachedUV: (size: Int, faces: MLXArray, bary: MLXArray)?

    public func setUV(_ uv: [Float], flipV: Bool = true) {
        cachedUV = nil
        var u = uv
        if flipV { for i in 0..<(u.count/2) { u[i*2+1] = 1 - u[i*2+1] } }
        vtxUv = MLXArray(u, [u.count/2, 2])
    }

    static func meanVertexNormals(_ v: [Float], _ f: [Int32], _ nv: Int, _ nf: Int) -> MLXArray {
        var vn = [Double](repeating: 0, count: nv*3)
        for t in 0..<nf {
            let a = Int(f[t*3]), b = Int(f[t*3+1]), c = Int(f[t*3+2])
            let e1 = [v[b*3]-v[a*3], v[b*3+1]-v[a*3+1], v[b*3+2]-v[a*3+2]]
            let e2 = [v[c*3]-v[a*3], v[c*3+1]-v[a*3+1], v[c*3+2]-v[a*3+2]]
            var n = [Double(e1[1]*e2[2]-e1[2]*e2[1]), Double(e1[2]*e2[0]-e1[0]*e2[2]), Double(e1[0]*e2[1]-e1[1]*e2[0])]
            let ln = (n[0]*n[0]+n[1]*n[1]+n[2]*n[2]).squareRoot()
            let inv = ln < 1e-12 ? 0 : 1.0/ln; n = n.map { $0*inv }
            for k in 0..<3 { vn[a*3+k]+=n[k]; vn[b*3+k]+=n[k]; vn[c*3+k]+=n[k] }
        }
        var out = [Float](repeating: 0, count: nv*3)
        for i in 0..<nv {
            let ln = (vn[i*3]*vn[i*3]+vn[i*3+1]*vn[i*3+1]+vn[i*3+2]*vn[i*3+2]).squareRoot()
            let inv = ln < 1e-12 ? 0 : 1.0/ln
            for k in 0..<3 { out[i*3+k] = Float(vn[i*3+k]*inv) }
        }
        return MLXArray(out, [nv, 3])
    }

    // ---- transforms ----
    private func mvArray(_ elev: Float, _ azim: Float) -> MLXArray {
        MLXArray(MeshRender.mvMatrix(elev: elev, azim: azim, dist: cameraDistance), [4, 4])
    }
    func project(_ pos: MLXArray, _ elev: Float, _ azim: Float) -> (cam: MLXArray, clip: MLXArray) {
        let n = pos.dim(0)
        let posw = concatenated([pos, ones([n, 1])], axis: 1)
        let cam = matmul(posw, mvArray(elev, azim).transposed(1, 0))
        let pc = matmul(cam, MLXArray(projM, [4, 4]).transposed(1, 0))
        return (cam, pc)
    }

    /// normal (abs/world) + position control maps, NHWC [res,res,3] in [0,1].
    public func renderControl(_ elev: Float, _ azim: Float, _ res: Int, bg: Float = 1) -> (MLXArray, MLXArray) {
        let (_, pc) = project(vtxPos, elev, azim)
        let (fi, ba) = SwiftRaster.rasterize(pc, faceArr, res)
        let maskF = (fi .> 0).reshaped([res, res, 1]).asType(.float32)
        let bgv = MLXArray(bg)
        var normal = SwiftRaster.interpolate(worldVN, fi, ba, faceArr)
        normal = clip(((normal * maskF + bgv * (1 - maskF)) + 1) * 0.5, min: 0, max: 1)
        let texPos = (0.5 - vtxPos / scaleFactor).asType(.float32)
        var position = SwiftRaster.interpolate(texPos, fi, ba, faceArr)
        position = clip(position * maskF + bgv * (1 - maskF), min: 0, max: 1)
        return (normal, position)
    }

    /// Pixel-space bounds of the geometry in the same camera as the bake, in row/column order.
    func projectedBounds(_ elev: Float, _ azim: Float, _ size: Int) -> (minX: Float, maxX: Float, minY: Float, maxY: Float)? {
        let (_, clip) = project(vtxPos, elev, azim)
        let x = clip[0..., 0] / clip[0..., 3]
        let y = clip[0..., 1] / clip[0..., 3]
        let s = Float(size - 1)
        let b = ((min(x).item(Float.self) * 0.5 + 0.5) * s + 0.5,
                 (max(x).item(Float.self) * 0.5 + 0.5) * s + 0.5,
                 (min(y).item(Float.self) * 0.5 + 0.5) * s + 0.5,
                 (max(y).item(Float.self) * 0.5 + 0.5) * s + 0.5)
        guard b.0.isFinite, b.1.isFinite, b.2.isFinite, b.3.isFinite, b.1 > b.0, b.3 > b.2 else { return nil }
        return b
    }

    /// Small scanline silhouette for local horizontal registration of cutout references.
    func silhouette(_ elev: Float, _ azim: Float, size: Int) -> [UInt8] {
        let (_, pc) = project(vtxPos, elev, azim)
        let (faces, _) = SwiftRaster.rasterize(pc, faceArr, size)
        return (faces .> 0).asType(.uint8).asArray(UInt8.self)
    }

    /// The dense source and low-poly target share normalization and camera frames.
    /// This visibility check prevents projecting a high-detail view through foreground geometry.
    private func viewDepth(_ elev: Float, _ azim: Float, _ res: Int) -> (MLXArray, MLXArray) {
        let (cam, pc) = project(vtxPos, elev, azim)
        let (fi, ba) = SwiftRaster.rasterize(pc, faceArr, res)
        return (SwiftRaster.interpolate(cam[0..., 2..<3], fi, ba, faceArr).reshaped([res * res]),
                (fi .> 0).reshaped([res * res]))
    }

    /// The reference cutout is registered to the dense source, not the decimated
    /// export mesh. A target fragment without a matching source depth cannot vote.
    /// Use the same normalized camera-Z tolerance as reference baking. Source and
    /// target face IDs themselves are unrelated after decimation.
    private static let sourceDepthTolerance: Float = 0.10
    func referenceVisibility(_ surface: SurfaceLookup, from source: MeshRender,
                             elevation: Float, azimuth: Float) -> MLXArray {
        let res = surface.faceIDs.dim(0)
        let (cam, _) = project(vtxPos,elevation,azimuth)
        let targetZ = SwiftRaster.interpolate(cam[0...,2..<3], surface.faceIDs, surface.barycentrics,
                                              faceArr).reshaped([res*res])
        let (sourceZ, covered) = source.viewDepth(elevation,azimuth,res)
        return ((surface.faceIDs.reshaped([res*res]) .> 0) .&& covered
                .&& (abs(targetZ-sourceZ) .< Self.sourceDepthTolerance)).reshaped([res,res,1])
    }

    /// UV-space rasterize → (tex_pos [T,T,3], tex_nrm [T,T,3], mask [T,T] bool).
    public func uvRasterize(_ texRes: Int) -> (MLXArray, MLXArray, MLXArray) {
        let (fi, ba) = uvFragments(texRes)
        let texPos = SwiftRaster.interpolate(vtxPos, fi, ba, faceArr)
        let texNrm = SwiftRaster.interpolate(worldVN, fi, ba, faceArr)
        return (texPos, texNrm, fi .> 0)
    }

    /// Triangle (zero-based) selected by the same native z-buffer and UV tie
    /// break as the bake. Only call with foreground receivers of this atlas.
    func repairFaceOwners(_ size: Int, receivers: MLXArray) -> MLXArray {
        take(uvFragments(size).0.reshaped([-1]), receivers, axis: 0) - 1
    }

    private func uvFragments(_ texRes: Int) -> (MLXArray,MLXArray) {
        if let c = cachedUV, c.size == texRes { return (c.faces,c.bary) }
        let nv = vtxUv.dim(0)
        let u = vtxUv[0..., 0].reshaped([nv, 1]), v = vtxUv[0..., 1].reshaped([nv, 1])
        let clipv = concatenated([u * 2 - 1, v * 2 - 1, zeros([nv, 1]), ones([nv, 1])], axis: 1)
        let (fi, ba) = SwiftRaster.rasterize(clipv, faceArr, texRes)
        cachedUV = (texRes,fi,ba)
        return (fi,ba)
    }

    /// Propagate color on each connected UV chart before extending background gutters.
    /// No nearest-neighbour jump across empty space into a different material island.
    func fillProjected(_ texture: MLXArray, _ mask: MLXArray) -> MLXArray {
        let n = texture.dim(0)
        var known = mask.asType(.uint8).asArray(UInt8.self)
        guard known.contains(1), known.contains(0) else { return texture }
        let face = uvFragments(n).0.asArray(Int32.self)
        var parent = Array(0..<vCount)
        func root(_ v:Int) -> Int {
            var i=v
            while parent[i] != i { parent[i]=parent[parent[i]]; i=parent[i] }
            return i
        }
        for f in stride(from:0,to:posIdx.count,by:3) {
            let a=root(Int(posIdx[f])), b=root(Int(posIdx[f+1])), c=root(Int(posIdx[f+2]))
            parent[b]=a; parent[c]=a
        }
        var chart=[-1]; chart.reserveCapacity(faceCount+1)
        for f in stride(from:0,to:posIdx.count,by:3) { chart.append(root(Int(posIdx[f]))) }
        // Store a source index, not three floating-point channels. Gather the
        // original colors on GPU once, rather than copying the atlas to the CPU.
        var donor = [Int32](repeating: -1,count:n*n), queue=[Int32]()
        // Seed only holes adjacent to valid texels (not every painted pixel).
        func neighbour(_ i:Int, _ d:Int) -> Int? {
            switch d {
            case 0: return i%n == 0 ? nil : i-1
            case 1: return i%n == n-1 ? nil : i+1
            case 2: return i<n ? nil : i-n
            default: return i>=n*(n-1) ? nil : i+n
            }
        }
        func copy(_ i:Int, _ j:Int) {
            donor[i] = known[j] == 1 ? Int32(j) : donor[j]
            known[i]=2; queue.append(Int32(i))
        }
        for i in known.indices where known[i]==0 && face[i]>0 {
            for d in 0..<4 {
                if let j=neighbour(i,d), known[j]==1, chart[Int(face[i])]==chart[Int(face[j])] {
                    copy(i,j); break
                }
            }
        }
        var head=0
        while head<queue.count {
            let j=Int(queue[head]); head+=1
            for d in 0..<4 {
                if let i=neighbour(j,d), known[i]==0, face[i]>0, chart[Int(face[i])]==chart[Int(face[j])] { copy(i,j) }
            }
        }
        queue.removeAll(keepingCapacity:false)
        // Global extension is only for padding and wholly unsupported islands.
        let (rr,cc)=Inpaint.edtIndices(covered:known.map{$0 != 0},H:n,W:n)
        for i in known.indices {
            if known[i] == 1 { donor[i]=Int32(i) }
            else if known[i] == 0 {
                let j=Int(rr[i])*n+Int(cc[i])
                donor[i] = known[j] == 1 ? Int32(j) : donor[j]
            }
        }
        return take(texture.reshaped([n*n,3]),MLXArray(donor),axis:0).reshaped([n,n,3])
    }

    /// Debug: render a texture onto the mesh at (elev,azim) using vtxUv. → [res,res,3], white bg.
    public func renderTextured(_ elev: Float, _ azim: Float, _ res: Int, _ tex: MLXArray) -> MLXArray {
        let lookup = texturedView(elev, azim, res, atlasSize: tex.dim(0))
        return MLX.where(lookup.mask,lookup.sample(tex),MLXArray(Float(1)))
    }

    /// Optional per-pixel correspondence for comparing the *same target mesh* across cameras.
    /// Face IDs are one-based (zero = background); barycentrics follow face vertex order.
    /// No lighting, occluded layers, dense-source correspondence or mip filtering is modeled.
    struct SurfaceLookup {
        let faceIDs, barycentrics: MLXArray
        /// Row-major atlas indices and weights [H,W,4] in TL,TR,BL,BR order.
        /// Valid only on visible pixels. Constructed only when explicitly requested.
        let footprint: () -> (indices: MLXArray, weights: MLXArray)
    }

    struct TextureLookup {
        let mask: MLXArray
        let sample: (MLXArray) -> MLXArray
        let surface: SurfaceLookup?
    }

    /// The normal rendering path does not retain extra fragment or footprint arrays.
    func texturedView(_ elev:Float, _ azim:Float, _ res:Int, atlasSize T:Int, includeSurface: Bool = false) -> TextureLookup {
        let (_, pc) = project(vtxPos, elev, azim)
        let (fi, ba) = SwiftRaster.rasterize(pc, faceArr, res)
        let uvm = SwiftRaster.interpolate(vtxUv, fi, ba, faceArr)             // [res,res,2]
        // Normalized texture coordinates address texel centers at (i + 0.5)/T.
        // bilinear() instead takes continuous array indices centered on integers.
        // This is a texture lookup, not the camera-to-screen projection in bakeMulti.
        let texel = clip(uvm * Float(T) - 0.5, min: 0, max: Float(T - 1))
        let rf = texel[0..., 0..., 1].reshaped([res * res])
        let cf = texel[0..., 0..., 0].reshaped([res * res])
        let visible=(fi .> 0).reshaped([res,res,1])
        eval(visible,rf,cf)
        let surface = includeSurface ? SurfaceLookup(faceIDs: fi, barycentrics: ba) {
            let (i,r,c) = Self.bilinearBase(rf,cf,T,T)
            let down = i + Int32(T)
            return (stacked([i,i+1,down,down+1],axis:1).reshaped([res,res,4]),
                    concatenated([(1-r)*(1-c),(1-r)*c,r*(1-c),r*c],axis:1).reshaped([res,res,4]))
        } : nil
        return TextureLookup(mask: visible, sample: { MeshRender.bilinear($0,rf,cf).reshaped([res,res,3]) },
                             surface: surface)
    }

    /// Bilinear gather: img [H,W,C] at (rowF,colF) [K] → [K,C].
    static func bilinear(_ img: MLXArray, _ rowF: MLXArray, _ colF: MLXArray) -> MLXArray {
        let H = img.dim(0), W = img.dim(1), C = img.dim(2)
        let (i00,fr,fc) = bilinearBase(rowF,colF,H,W)
        let imgF = img.reshaped([H * W, C])
        let g00 = take(imgF, i00, axis: 0), g01 = take(imgF, i00 + 1, axis: 0)
        let g10 = take(imgF, i00 + Int32(W), axis: 0), g11 = take(imgF, i00 + Int32(W) + 1, axis: 0)
        return g00 * (1 - fr) * (1 - fc) + g01 * (1 - fr) * fc + g10 * fr * (1 - fc) + g11 * fr * fc
    }

    private static func bilinearBase(_ rowF: MLXArray, _ colF: MLXArray, _ H: Int, _ W: Int)
        -> (MLXArray,MLXArray,MLXArray) {
        let r0 = clip(floor(rowF), min: 0, max: Float(H - 2)).asType(.int32)
        let c0 = clip(floor(colF), min: 0, max: Float(W - 2)).asType(.int32)
        let fr = (rowF - r0.asType(.float32)).reshaped([-1, 1])
        let fc = (colF - c0.asType(.float32)).reshaped([-1, 1])
        return (r0 * Int32(W) + c0,fr,fc)
    }

    /// Back-sample (gather) bake of several color sets sharing one geometry pass.
    /// viewSets: [set][view] = MLXArray [H,W,3]. Returns ([texture per set], covered mask).
    public func bakeMulti(_ viewSets: [[MLXArray]], _ elevs: [Float], _ azims: [Float],
                          textureSize: Int, exp: Float = 6, weights: [Float]? = nil, eps: Float = 0.05,
                          viewMasks: [MLXArray]? = nil, sourceRenderer: MeshRender? = nil,
                          dominantView: Bool = false, centeredSamples: Bool = false,
                          observation: ((Int, MLXArray, MLXArray, MLXArray, MLXArray) -> Void)? = nil)
        -> (textures: [MLXArray], covered: MLXArray) {
        let w = weights ?? [Float](repeating: 1, count: elevs.count)
        let T = textureSize
        let (texPos3, texNrm3, uvMask) = uvRasterize(T)
        let K = T * T
        let P = texPos3.reshaped([K, 3]), Nn = texNrm3.reshaped([K, 3])
        // Camera rotations are orthonormal: the normal length is identical in every view.
        let normalLength = clip(sqrt(sum(Nn * Nn, axis: 1)), min: 1e-8, max: Float.greatestFiniteMagnitude)
        let Pw = concatenated([P, ones([K, 1])], axis: 1)            // [K,4]
        let nsets = viewSets.count
        var accs = (0..<nsets).map { _ in MLX.zeros([K, 3]) }
        var wsum = MLX.zeros([K, 1])
        let cosThr = cos(75.0 * Float.pi / 180)
        let proj = MLXArray(projM, [4, 4])
        let vertPosw = concatenated([vtxPos, ones([vtxPos.dim(0), 1])], axis: 1)
        for vi in 0..<elevs.count {
            let H = viewSets[0][vi].dim(0), Wd = viewSets[0][vi].dim(1)
            let mv = mvArray(elevs[vi], azims[vi])
            let posCamAll = matmul(vertPosw, mv.transposed(1, 0))
            let posClipAll = matmul(posCamAll, proj.transposed(1, 0))
            let (fiD, baD) = SwiftRaster.rasterize(posClipAll, faceArr, H)
            let depthMap = SwiftRaster.interpolate(posCamAll[0..., 2..<3], fiD, baD, faceArr).reshaped([H * Wd])
            let covd = (fiD .> 0).reshaped([H * Wd])
            let pc = matmul(Pw, mv.transposed(1, 0))                 // [K,4]
            let pcp = matmul(pc, proj.transposed(1, 0))
            let ndc0 = pcp[0..., 0] / pcp[0..., 3], ndc1 = pcp[0..., 1] / pcp[0..., 3]
            let zc = pc[0..., 2]
            let colF = (ndc0 * 0.5 + 0.5) * Float(Wd - 1) + 0.5
            let rowF = (0.5 + 0.5 * ndc1) * Float(H - 1) + 0.5
            let inside = (colF .>= 0) .&& (colF .<= Float(Wd - 1)) .&& (rowF .>= 0) .&& (rowF .<= Float(H - 1))
            let ri = clip(rowF.asType(.int32), min: 0, max: Int32(H - 1))
            let ci = clip(colF.asType(.int32), min: 0, max: Int32(Wd - 1))
            let flat = ri * Int32(Wd) + ci
            let covAt = take(covd, flat, axis: 0)
            let depthAt = take(depthMap, flat, axis: 0)
            var vis = (inside .&& covAt .&& (abs(zc - depthAt) .< eps) .&& uvMask.reshaped([K])).asType(.float32)
            if let sourceRenderer {
                let (depth, coverage) = sourceRenderer.viewDepth(elevs[vi], azims[vi], H)
                let visibleSource = take(coverage, flat, axis: 0) .&& (abs(zc - take(depth, flat, axis: 0)) .< Self.sourceDepthTolerance)
                vis = vis * visibleSource.asType(.float32)
            }
            let camZ = matmul(Nn, mv[2, 0..<3].reshaped([3,1])).reshaped([K])
            let cosv = -camZ / normalLength
            let cosw = MLX.where(cosv .>= cosThr, pow(clip(cosv, min: 0, max: Float.greatestFiniteMagnitude), exp), MLXArray(Float(0))) * w[vi]
            // SwiftRaster tests coverage at (pixel + 0.5). Integer image indices
            // already denote pixel centers in the bilinear sampler.
            let offset: Float = centeredSamples ? 0.5 : 0
            let rfc = clip(rowF-offset, min: 0, max: Float(H - 1)), cfc = clip(colF-offset, min: 0, max: Float(Wd - 1))
            if let masks = viewMasks {
                // Only solid foreground is trusted; ignore anti-aliased cutout edges.
                let alpha = MeshRender.bilinear(masks[vi], rfc, cfc).reshaped([K])
                vis = vis * (alpha .> 0.92).asType(.float32)
            }
            let wgt = (vis * cosw).reshaped([K, 1])
            observation?(vi, rfc, cfc, wgt, uvMask)
            if dominantView {
                // Pick the most face-on visible photograph; ties retain the first camera.
                // Averaging different placements of a stripe produces a false second edge.
                let wins = wgt .> wsum
                for si in 0..<nsets {
                    accs[si] = MLX.where(wins, MeshRender.bilinear(viewSets[si][vi], rfc, cfc), accs[si])
                }
                wsum = maximum(wsum, wgt)
            } else {
                wsum = wsum + wgt
                for si in 0..<nsets { accs[si] = accs[si] + MeshRender.bilinear(viewSets[si][vi], rfc, cfc) * wgt }
            }
            eval(accs + [wsum])
        }
        let wsafe = clip(wsum, min: 1e-8, max: Float.greatestFiniteMagnitude)
        let covered = (wsum[0..., 0] .> 1e-8).reshaped([T, T])
        let texs = accs.map { (dominantView ? $0 : $0 / wsafe).reshaped([T, T, 3]) }
        return (texs, covered)
    }

    /// Fill un-painted texels; matches the Python reference exactly (see `Inpaint`):
    /// clip -> scipy-EDT nearest fill -> uint8 round-trip with OpenCV `INPAINT_NS` on the holes.
    /// Painted texels come back exactly as Python returns them (uint8-quantized by the NS pass).
    public static func inpaint(_ texture: MLXArray, _ mask: MLXArray) -> MLXArray {
        let H = texture.dim(0), W = texture.dim(1)
        let tex = texture.asType(.float32).asArray(Float.self)
        let covered = mask.reshaped([H * W]).asType(.int32).asArray(Int32.self).map { $0 != 0 }
        let filled = Inpaint.fill(texture: tex, covered: covered, H: H, W: W)
        return MLXArray(filled, [H, W, 3])
    }

    /// Exact scipy `distance_transform_edt(..., return_indices=True)` nearest-covered indices
    /// (exposed for the parity gate, which asserts index-exact tie-breaking).
    public static func edtIndices(_ mask: MLXArray) -> (rows: MLXArray, cols: MLXArray) {
        let H = mask.dim(0), W = mask.dim(1)
        let covered = mask.reshaped([H * W]).asType(.int32).asArray(Int32.self).map { $0 != 0 }
        let (r, c) = Inpaint.edtIndices(covered: covered, H: H, W: W)
        return (MLXArray(r, [H, W]), MLXArray(c, [H, W]))
    }
}
