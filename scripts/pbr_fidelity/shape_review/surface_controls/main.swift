import Foundation
import MLX
@testable import HunyuanPaintMLX
// Produce decoder control slots from actual chosen camera poses, not new reference photos.
func run() throws {
    let a=CommandLine.arguments
    func invalid(_ msg:String)->NSError {NSError(domain:"SurfaceControls",code:1,userInfo:[NSLocalizedDescriptionKey:msg])}
    guard a.count==4 else {throw invalid("Expected PARENT_DIR PLAN.json NEW_DIR")}
    let fm=FileManager.default, parent=URL(fileURLWithPath:a[1]), dest=URL(fileURLWithPath:a[3])
    let plan=try JSONDecoder().decode(Plan.self,from:Data(contentsOf:URL(fileURLWithPath:a[2])))
    guard plan.valid() else {throw invalid("Invalid six-camera plan: centro and ancho must be supplied together with finite values and positive width")}
    let m=try Data(contentsOf:parent.appendingPathComponent("mesh.tmesh"))
    guard m.count>=8 && m.count%4==0 else {throw invalid("Invalid tmesh")}
    let w=m.withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))},nv=Int(w[0]),nf=Int(w[1])
    guard nv>0,nf>0,w.count==2+8*nv+3*nf else {throw invalid("Invalid mesh header")}
    let f=Array(w.suffix(3*nf)); guard f.allSatisfy({Int($0)<nv}) else {throw invalid("Bad face index")}
    let render=MeshRender()
    render.loadMesh(w[2..<2+3*nv].map(Float.init(bitPattern:)),f)
    render.setUV(w[2+6*nv..<2+8*nv].map(Float.init(bitPattern:)),flipV:false)
    try fm.createDirectory(at:dest,withIntermediateDirectories:false)
    func write<T>(_ d:[T],_ name:String)throws {try d.withUnsafeBytes{try Data($0).write(to:dest.appendingPathComponent(name),options:.withoutOverwriting)}}
    let basis=MLXArray([Float(0),0,0,1,0,0,0,1,0,0,0,1],[4,3]), tri=MLXArray(render.posIdx,[nf,3])
    for (k,v) in zip(["front","left","back","right","top","bottom"],plan.camaras) {
        let (e,a)=(v[0],v[1])
        let original=render.project(render.vtxPos,e,a).clip
        let basisClip=render.project(basis,e,a).clip
        let fi,ba,n,p,exportBasis:MLXArray
        if let center=plan.centro,let width=plan.ancho {
            let origin=render.project(MLXArray(center,[1,3]),e,a).clip
            let factor=render.orthoScale/width
            let pc=cropClip(original,around:origin,factor:factor)
            exportBasis=cropClip(basisClip,around:origin,factor:factor)
            (fi,ba)=SwiftRaster.rasterize(pc,tri,512)
            (n,p)=cropControls(render,fi,ba,tri)
            try write(pc.asArray(Float.self),k+"-vertices-clip.f32")
            try write(ba.asArray(Float.self),k+"-bary.f32")
        } else {
            (n,p)=render.renderControl(e,a,512)
            (fi,ba)=SwiftRaster.rasterize(original,tri,512)
            exportBasis=basisClip
        }
        try write(n.asArray(Float.self),k+"-n.f32");try write(p.asArray(Float.self),k+"-p.f32")
        try write(fi.asArray(Int32.self),k+"-face.i32");try write(SwiftRaster.interpolate(render.vtxUv,fi,ba,tri).asArray(Float.self),k+"-uv.f32")
        try write(exportBasis.asArray(Float.self),k+"-clip-basis.f32")
    }
}
do {try run()} catch {FileHandle.standardError.write(Data((error.localizedDescription+"\n").utf8));exit(2)}
