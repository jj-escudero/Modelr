// Isolated paired QA. Call the actual public RGB painter, not a PBR decoder
// with an output dropped. Only the six final native views are used, not its UV.
import Foundation
import MLX
@testable import HunyuanPaintMLX

func bad(_ s:String)->NSError {NSError(domain:"RGBExpertQA",code:1,userInfo:[NSLocalizedDescriptionKey:s])}
func run() throws {
    var a=CommandLine.arguments;let fm=FileManager.default
    let nuisance=a.last=="--nuisance-calibration"; if nuisance {a.removeLast()}
    guard a.count==6, let seed=UInt64(a[4]) else {throw bad("usage: mesh.tmesh capsule compat-models seed newOutput")}
    let data=try Data(contentsOf:URL(fileURLWithPath:a[1]))
    guard data.count>=8 && data.count%4==0 else {throw bad("truncated mesh")}
    let w=data.withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))},nv=Int(w[0]),nf=Int(w[1])
    guard nv>0,nf>0,w.count==2+8*nv+3*nf else {throw bad("mesh size")}
    let p=w[2..<2+3*nv].map(Float.init(bitPattern:)),f=Array(w.suffix(3*nf))
    guard p.allSatisfy(\.isFinite),f.allSatisfy({Int($0)<nv}) else {throw bad("mesh values")}
    let mesh=LoadedMesh(vertices:p,faces:f),cap=URL(fileURLWithPath:a[2]),out=URL(fileURLWithPath:a[5])
    guard !fm.fileExists(atPath:out.path) else {throw bad("destination exists")}
    try fm.createDirectory(at:out,withIntermediateDirectories:false)
    let pipe=PaintPipeline(weightsRoot:a[3],res:512,steps:6,tex:512,superRes:false)
    let angles:[(String,Float,Float)]=[("front",0,0),("left",0,90),("back",0,180),("right",0,270),("top",90,0),("bottom",-90,180)]
    let R=MeshRender();R.loadMesh(p,f)
    for (name,e,z) in angles {
        let (normal,pos)=R.renderControl(e,z,512)
        for (tag,m) in [("n",normal),("p",pos)] {
            let b=m.asArray(Float.self)
            let expected=try Data(contentsOf:cap.appendingPathComponent(name+"-"+tag+".f32"))
            guard expected.count==b.count*4 else {throw bad("control size")}
            let exact=expected.withUnsafeBytes { bytes in
                let other=bytes.bindMemory(to:Float.self)
                return b.indices.allSatisfy{ abs(b[$0]-other[$0])<=1e-5 }
            }
            guard exact else {throw bad("control frame mismatch "+name+" "+tag)}
            try b.withUnsafeBytes{try Data($0).write(to:out.appendingPathComponent(name+"-"+tag+".f32"),options:.withoutOverwriting)}
        }
    }
    for arm in (nuisance ? ["parent","matte","metal"] : ["parent","repeat","finish","pigment"]) {
        let image=cap.appendingPathComponent((arm=="repeat" ? "parent":arm)+".png");var last:Data?, previews=0
        guard let _=try pipe.paintRGB(mesh:mesh,imagePath:image.path,denseMesh:mesh,referencePaths:[:],guidance:2,seed:seed,onProgress:{msg,_ in print(arm,msg)},onViews:{ bytes in previews+=1; last=bytes }),
                let last,previews==2 else {throw bad("RGB public path or last view missing")}
        try last.write(to:out.appendingPathComponent(arm+".png"),options:.withoutOverwriting)
        MLX.Memory.clearCache()
    }
}
do {try run()} catch {FileHandle.standardError.write(Data((error.localizedDescription+"\n").utf8));exit(2)}
