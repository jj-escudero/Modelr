import Foundation
import MLX
import Hy3DMLX
@testable import HunyuanPaintMLX
// New control only. No project history is created or modified.
let args=CommandLine.arguments
precondition([9,11].contains(args.count),"control shape.glb NEW-output seed face-limit FRONT LEFT BACK RIGHT TOP BOTTOM")
let work=URL(fileURLWithPath:args[2],isDirectory:true)
guard !FileManager.default.fileExists(atPath:work.path) else {fatalError("Use a new folder")}
let base=FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/Modelr-Multiview")
let input=URL(fileURLWithPath:args[1])
func loadShape(_ url:URL) throws -> (vertices:[SIMD3<Float>], faces:[(UInt32,UInt32,UInt32)]) {
    if url.pathExtension=="glb" {let m=try GLB.read(url);return (m.vertices,m.faces)}
    let data=try Data(contentsOf:url);let w=data.withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))}
    precondition(w.count>=2,"Empty source");let nv=Int(w[0]),nf=Int(w[1])
    precondition(nv>0 && nf>0 && w.count==2+6*nv+3*nf,"Expected unpainted .mesh")
    let v=(0..<nv).map { i in SIMD3(Float(bitPattern:w[2+3*i]),Float(bitPattern:w[3+3*i]),Float(bitPattern:w[4+3*i])) }
    let off=2+6*nv
    let f:[(UInt32,UInt32,UInt32)]=(0..<nf).map{ i in (w[off+3*i],w[off+3*i+1],w[off+3*i+2]) }
    return (v,f)
}
let original=try loadShape(input)
let limited=try MeshDecimator.limit(positions:original.vertices,faces:original.faces.map{SIMD3($0.0,$0.1,$0.2)},maximum:Int(args[4])!)
let mesh=LoadedMesh(vertices:limited.positions.flatMap{[$0.x,$0.y,$0.z]},faces:limited.faces.flatMap{[$0.x,$0.y,$0.z]})
let front=args[5],refs=Dictionary(uniqueKeysWithValues:zip(["left","back","right","top","bottom"],args[6...]))
print("shape faces:",original.faces.count,"paint input faces:",limited.faces.count);fflush(stdout)
try FileManager.default.createDirectory(at:work,withIntermediateDirectories:false)
// Save the true indexed receiver (xatlas has not duplicated corners yet).
try MeshDecimator.serialize(positions: limited.positions, faces: limited.faces)
    .write(to: work.appendingPathComponent("entrada-paint.mesh"), options: .withoutOverwriting)
let repair=PBRSurfaceRepair(work:work){mode in
    let proc=Process()
    proc.executableURL=base.appendingPathComponent("pbr-runtime/bin/python3")
    proc.arguments=["-B",".derived/Build/Products/Debug/Modelr Multiview.app/Contents/Resources/app_worker.py",mode,work.path,front]+["left","right","back","top","bottom"].compactMap{refs[$0]}
    var env=ProcessInfo.processInfo.environment
    env.removeValue(forKey:"PYTHONHOME"); env.removeValue(forKey:"PYTHONPATH")
    for key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"] {env[key]="1"}
    proc.environment=env
    try proc.run(); proc.waitUntilExit()
    guard proc.terminationStatus==0 else {throw NSError(domain:"worker "+mode,code:Int(proc.terminationStatus))}
}
let pipe=PaintPipeline(weightsRoot:base.appendingPathComponent("models/.compat/paint-large").path,res:512,steps:10,tex:2048,superRes:false)
let out=try pipe.paintPBR(mesh:mesh,imagePath:front,seed:UInt64(args[3])!,debugPathPrefix:work.appendingPathComponent("audit").path,onProgress:{s,_ in print(s);fflush(stdout)},diffusionReferencePaths:refs,surfaceRepair:repair,onRepairMesh:{v,f,uv in try PaintMeshWriter.write(vertices:v,faces:f,uvs:uv,to:work.appendingPathComponent("mesh.tmesh"))})!

try out.albedoPNG.write(to:work.appendingPathComponent("albedo.png"))
try out.metallicRoughnessPNG.write(to:work.appendingPathComponent("mr.png"))
try MeshExporter.export(meshURL:work.appendingPathComponent("mesh.tmesh"),texture:work.appendingPathComponent("albedo.png"),metallicRoughness:work.appendingPathComponent("mr.png"),format:.glb,to:work.appendingPathComponent("control.glb"))
