import Foundation
import MLX
@testable import HunyuanPaintMLX

// Replay the saved Balanced generation with the production pipeline, retaining worker evidence.
let args = CommandLine.arguments
precondition(args.count == 4, "replay projectID paintedID NEW-output-folder")
let home = FileManager.default.homeDirectoryForCurrentUser
let base = home.appendingPathComponent("Library/Application Support/Modelr-Multiview")
let work = URL(fileURLWithPath:args[3],isDirectory:true)
guard !FileManager.default.fileExists(atPath:work.path) else {fatalError("Use a new folder")}
let rows = try JSONSerialization.jsonObject(with: Data(contentsOf:base.appendingPathComponent("projects.json"))) as! [[String:Any]]
let project = rows.first{$0["id"] as? String == args[1]}!
let gens = project["generationsRaw"] as! [[String:Any]]
let g = gens.first{$0["id"] as? String == args[2]}!
let shape = gens.first{$0["id"] as? String == g["sourceShapeID"] as? String}!
let dir = base.appendingPathComponent("projects").appendingPathComponent(args[1])
func file(_ key:String)->URL { dir.appendingPathComponent(key) }
let front = file(g["inputFileName"] as! String).path
let refs = (g["multiViewImagesRaw"] as! [String:String]).mapValues{file($0).path}
precondition(g["paintModelRaw"] as? String == "large" && g["paintTexRaw"] as? Int == 2048 && g["paintResRaw"] as? Int == 512 && g["paintStepsRaw"] as? Int == 10 && g["paintSuperresRaw"] as? Bool == false && g["paintDenseBakeUsedRaw"] as? Bool == false && g["paintProjectedReferencesRaw"] as? Bool == false && g["paintOcclusionRepairUsedRaw"] as? Bool == true && g["paintPreservedUVRaw"] as? Bool == false && g["paintDiffusionReferenceCountRaw"] as? Int == refs.count+1)
let meshData = try Data(contentsOf:file(shape["meshFileName"] as! String))
let w = meshData.withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))}
let nv=Int(w[0]),nf=Int(w[1])
precondition(w.count==2+6*nv+3*nf)
let mesh=LoadedMesh(vertices:w[2..<2+3*nv].map(Float.init(bitPattern:)),faces:Array(w.suffix(nf*3)))
try FileManager.default.createDirectory(at:work,withIntermediateDirectories:false)
try JSONSerialization.data(withJSONObject:g,options:.prettyPrinted).write(to:work.appendingPathComponent("generation.json"))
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
let out=try pipe.paintPBR(mesh:mesh,imagePath:front,seed:(g["paintSeedRaw"] as! NSNumber).uint64Value,debugPathPrefix:work.appendingPathComponent("audit").path,onProgress:{s,_ in print(s);fflush(stdout)},diffusionReferencePaths:refs,surfaceRepair:repair,onRepairMesh:{v,f,uv in try PaintMeshWriter.write(vertices:v,faces:f,uvs:uv,to:work.appendingPathComponent("mesh.tmesh"))})!
for (name,key,data) in [("albedo","paintedTextureFileName",out.albedoPNG),("mr","paintedMRFileName",out.metallicRoughnessPNG)]{
    try data.write(to:work.appendingPathComponent(name+".png"))
    print(name,"identical archived PNG:",data == (try Data(contentsOf:file(g[key] as! String))))
}
