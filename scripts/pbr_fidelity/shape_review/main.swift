import Foundation
import CryptoKit
import ImageIO
import MLX
import Hy3DMLX
@testable import HunyuanPaintMLX

struct Request: Decodable {
    let shape: String, seed: String, faceLimit: Int, references: [String:String]
    let denseMesh: String?, preservedUV: String?, reviewer: String?, projectReferences: Bool?, traceInitialConditioning: Bool?
}
let fm = FileManager.default
func err(_ m:String) -> NSError { NSError(domain:"ShapeReview",code:1,userInfo:[NSLocalizedDescriptionKey:m]) }
func url(_ s:String) throws -> URL {
    guard s.hasPrefix("/") else { throw err("Expected absolute path: "+s) }
    return URL(fileURLWithPath:s)
}
func fileHash(_ u: URL) throws -> String {
    let f=try FileHandle(forReadingFrom:u); defer {try? f.close()}
    var h=SHA256()
    while let d=try f.read(upToCount:1<<20), !d.isEmpty { h.update(data:d) }
    return h.finalize().map {String(format:"%02x",$0)}.joined()
}
func json(_ d:[String:Any], _ u:URL) throws {
    try JSONSerialization.data(withJSONObject:d,options:[.sortedKeys,.prettyPrinted]).write(to:u,options:.withoutOverwriting)
}
func invoke(_ executable:URL, _ args:[String], _ env:[String:String]?=nil) throws {
    let proc=Process();proc.executableURL=executable;proc.arguments=args
    if let env { proc.environment=env }
    try proc.run();proc.waitUntilExit()
    guard proc.terminationReason == .exit,proc.terminationStatus==0 else {throw err("Failed: "+executable.path+" status "+String(proc.terminationStatus))}
}
func export(_ dir: URL, mesh: URL, name:String) throws {
    try MeshExporter.export(meshURL:mesh,texture:dir.appendingPathComponent("albedo.png"),
        metallicRoughness:dir.appendingPathComponent("mr.png"),format:.glb,to:dir.appendingPathComponent(name))
}
// Synchronous handshake. A trusted reviewer may only return a new float RGB atlas.
// Hash-check the parent after the reviewer; no artifact ever goes into a project.
func callback(_ work:URL, _ reviewer:URL?) -> PBRAlbedoReviewer { { s, cancelled in
    let d=work.appendingPathComponent("parent"), path={ (name:String) in d.appendingPathComponent(name) }
    try fm.createDirectory(at:d,withIntermediateDirectories:false)
    try PaintMeshWriter.write(vertices:s.vertices,faces:s.faces,uvs:s.uvs,normals:s.normals,to:path("mesh.tmesh"))
    for (name,values) in [("albedo",s.albedo),("mr",s.metallicRoughness)] {
        guard !cancelled() else { throw CancellationError() }
        try values.withUnsafeBytes {try Data($0).write(to:path(name+".f32"),options:.withoutOverwriting)}
        guard let png=pngData(MLXArray(values,[s.size,s.size,3])) else { throw err("PNG serialization failed") }
        try png.write(to:path(name+".png"),options:.withoutOverwriting)
    }
    try export(d,mesh:path("mesh.tmesh"),name:"checkpoint.glb")
    let names=["mesh.tmesh","albedo.f32","mr.f32","albedo.png","mr.png","checkpoint.glb"]
    let sums=try Dictionary(uniqueKeysWithValues:names.map {($0,try fileHash(path($0)))})
    try json(["schema":1,"size":s.size,"layout":"little-endian float32 HWC RGB, top-left","sha256":sums],path("snapshot.json"))
    guard let reviewer else { return nil }
    let manifestHash=try fileHash(path("snapshot.json"))
    let candidate=work.appendingPathComponent("reviewed-albedo.f32")
    guard !fm.fileExists(atPath:candidate.path) else { throw err("Review output already exists") }
    // Exporting diagnostic PNGs may have re-populated the allocator cache.
    MLX.Memory.clearCache()
    try json(["stage":"before external reviewer","mlxActiveBytes":MLX.Memory.activeMemory,
              "mlxCacheBytes":MLX.Memory.cacheMemory,"mlxPeakBytes":MLX.Memory.peakMemory],
             work.appendingPathComponent("pre-review-memory.json"))
    try invoke(reviewer,[d.path,candidate.path])
    guard try fileHash(path("snapshot.json")) == manifestHash else { throw err("Reviewer modified manifest") }
    for n in names where try fileHash(path(n)) != sums[n] { throw err("Reviewer modified parent: "+n) }
    guard fm.fileExists(atPath:candidate.path) else { return nil }
    let attrs=try fm.attributesOfItem(atPath:candidate.path)
    guard attrs[.type] as? FileAttributeType == .typeRegular,
          (attrs[.size] as? NSNumber)?.intValue == s.albedo.count*4 else {throw err("Not a correctly sized raw RGB atlas")}
    let data=try Data(contentsOf:candidate)
    guard data.count == s.albedo.count*4 else {throw err("Truncated reviewer output")}
    let values=data.withUnsafeBytes{Array($0.bindMemory(to:Float.self))}
    guard values.allSatisfy({ $0.isFinite && $0>=0 && $0<=1 }) else {throw err("Reviewer output outside normalized range")}
    return values
} }

let args=CommandLine.arguments
guard args.count==3 || (args.count==4 && args[1]=="--self-test") else { throw err("shape-review REQUEST.json NEW_DIR | --self-test NEW_DIR [ABS_REVIEWER]") }
let work=try url(args[2])
guard !fm.fileExists(atPath:work.path) else { throw err("Output must be new") }
if args[1]=="--self-test" {
    try fm.createDirectory(at:work,withIntermediateDirectories:false)
    let v:[Float]=[0,0,0,1,0,0,0,1,0], norm:[Float]=[0,0,1,0,0,1,0,0,1]
    let parent=MLXArray((0..<12).map {Float($0)/12},[2,2,3])
    let output=try PBRMaterialReview.apply(callback(work,try args.count==4 ? url(args[3]):nil),
        vertices:v,faces:[0,1,2],uvs:[0,0,1,0,0,1],normals:norm,size:2,albedo:parent,mr:1-parent,cancelled:{false})
    guard let output else { throw err("Cancelled") }
    print("fixture albedo:",output.asArray(Float.self));exit(0)
}
let requestData=try Data(contentsOf:URL(fileURLWithPath:args[1])), q=try JSONDecoder().decode(Request.self,from:requestData)
let required=["front","left","back","right"], all=required+["top","bottom"]
guard q.faceLimit>0,let seed=UInt64(q.seed),Set(required).isSubset(of:q.references.keys),
      Set(q.references.keys).isSubset(of:all) else { throw err("Invalid seed, limit or reference view set") }
let refs=try q.references.mapValues{try url($0)}
for (k,u) in refs {
    guard let image=CGImageSourceCreateWithURL(u as CFURL,nil),CGImageSourceCreateImageAtIndex(image,0,nil) != nil else {throw err("Unreadable "+k+" reference")}
}
let file=try url(q.shape), original: LoadedMesh
if file.pathExtension.lowercased()=="glb" {
    let g=try GLB.read(file)
    original=LoadedMesh(vertices:g.vertices.flatMap{[$0.x,$0.y,$0.z]},faces:g.faces.flatMap{[$0.0,$0.1,$0.2]})
} else if let loaded=PaintEngine.loadShapeMesh(file,uvURL:try q.preservedUV.map(url)) { original=loaded }
else {throw err("Expected Modelr shape .mesh or geometry-only Modelr shape GLB")}
guard original.faces.allSatisfy({Int($0)<original.vertexCount}),original.faceCount>0,original.vertices.allSatisfy(\.isFinite) else { throw err("Invalid shape") }
if q.preservedUV != nil && (file.pathExtension.lowercased()=="glb" || original.faceCount>q.faceLimit) {throw err("Preserve UV requires a matching untouched .mesh target")}
let dense=try q.denseMesh.map { path -> LoadedMesh in guard let m=PaintEngine.loadShapeMesh(try url(path),retainNormals:false) else {throw err("Invalid dense mesh")};return m }
let reviewer=try q.reviewer.map(url)
if let reviewer, !fm.isExecutableFile(atPath:reviewer.path) {throw err("Reviewer not executable")}
let script=URL(fileURLWithPath:#filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("pbr_occlusion_trial/app_worker.py").standardizedFileURL
let base=fm.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/Modelr-Multiview")
let python=base.appendingPathComponent("pbr-runtime/bin/python3")
guard fm.isReadableFile(atPath:script.path),fm.isExecutableFile(atPath:python.path) else {throw err("Missing checkout worker or runtime: "+script.path)}
try fm.createDirectory(at:work,withIntermediateDirectories:false)
try requestData.write(to:work.appendingPathComponent("request.json"),options:.withoutOverwriting)
let mesh:LoadedMesh
if original.faceCount>q.faceLimit {
    let v=original.vertices, f=original.faces
    let limited=try MeshDecimator.limit(positions:stride(from:0,to:v.count,by:3).map{SIMD3(v[$0],v[$0+1],v[$0+2])},
       faces:stride(from:0,to:f.count,by:3).map{SIMD3(f[$0],f[$0+1],f[$0+2])},maximum:q.faceLimit)
    let prepared=work.appendingPathComponent("entrada-paint.mesh")
    try MeshDecimator.serialize(positions:limited.positions,faces:limited.faces).write(to:prepared)
    guard let m=PaintEngine.loadShapeMesh(prepared) else {throw err("Cannot read prepared target")};mesh=m
} else { mesh=original }
try json(["checkoutWorker":script.path,"workerSHA256":try fileHash(script),"shapeSHA256":try fileHash(file),
          "guideSHA256":try refs.mapValues(fileHash),"seed":q.seed,"faceCount":mesh.faceCount,
          "steps":10,"texture":2048,"resolution":512],work.appendingPathComponent("run.json"))
let repair=PBRSurfaceRepair(work:work,traceInitialConditioning:q.traceInitialConditioning==true){mode in
    var env=ProcessInfo.processInfo.environment
    env.removeValue(forKey:"PYTHONHOME");env.removeValue(forKey:"PYTHONPATH")
    for k in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"] {env[k]="1"}
    try invoke(python,["-B",script.path,mode,work.path]+["front","left","right","back","top","bottom"].compactMap{refs[$0]?.path},env)
}
let pipe=PaintPipeline(weightsRoot:base.appendingPathComponent("models/.compat/paint-large").path,res:512,steps:10,tex:2048,superRes:false)
guard let out=try pipe.paintPBR(mesh:mesh,imagePath:refs["front"]!.path,denseMesh:dense,
    referencePaths:q.projectReferences==true ? refs.mapValues(\.path):[:],seed:seed,
    onProgress:{s,_ in print(s);fflush(stdout)},diffusionReferencePaths:refs.mapValues(\.path),
    surfaceRepair:repair,albedoReviewer:callback(work,reviewer),
    onRepairMesh:{v,f,u in try PaintMeshWriter.write(vertices:v,faces:f,uvs:u,to:work.appendingPathComponent("mesh.tmesh"))})
else {throw err("Paint failed")}
let final=work.appendingPathComponent("result");try fm.createDirectory(at:final,withIntermediateDirectories:false)
let meshURL=final.appendingPathComponent("mesh.tmesh")
try PaintMeshWriter.write(vertices:out.vertices,faces:out.faces,uvs:out.uvs,normals:out.normals,to:meshURL)
try out.albedoPNG.write(to:final.appendingPathComponent("albedo.png"))
try out.metallicRoughnessPNG.write(to:final.appendingPathComponent("mr.png"))
try export(final,mesh:meshURL,name:"result.glb")
