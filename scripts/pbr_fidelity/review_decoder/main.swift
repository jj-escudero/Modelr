import Foundation
import CryptoKit
import ImageIO
import MLX
import MLXRandom
@testable import HunyuanPaintMLX
// Isolated decoder: use the same production conditioning + UniPC schedule,
// with calibrated crops of the SAME global mesh and four cardinal photographs plus independently optional top/bottom photographs.
var args=CommandLine.arguments
func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(2)
}
let normalPulsePair=args.contains("--normal-pulse-pair")
args.removeAll{$0=="--normal-pulse-pair"}
let checkpointResidualNorm=args.contains("--checkpoint-residual-norm")
args.removeAll{$0=="--checkpoint-residual-norm"}
let rawPhotoCold=args.contains("--checkpoint-raw-photo")
args.removeAll{$0=="--checkpoint-raw-photo"}
let nativeStart=args.contains("--native-start")
args.removeAll{$0=="--native-start"}
let checkInputs = args.contains("--check-inputs")
if let i=args.firstIndex(of:"--check-inputs") { args.remove(at:i) }
let checkpointDino=args.contains("--checkpoint-dino-input"), projectedNull=args.contains("--project-null-dino")
args.removeAll{$0=="--checkpoint-dino-input" || $0=="--project-null-dino"}
var solePhoto:String?
if let i=args.firstIndex(of:"--canonical-photo") {
    guard i+1<args.count else{fail("Supply the original donor camera")}
    solePhoto=args[i+1];args.removeSubrange(i...i+1)
}
let layoutImpulse=args.contains("--expert-layout-impulse")
args.removeAll{$0=="--expert-layout-impulse"}
var expertURL:URL?
if let i=args.firstIndex(of:"--single-photo-experts") {
    guard i+1<args.count else{fail("Supply enrolled expert weights")}
    expertURL=URL(fileURLWithPath:args[i+1]);args.removeSubrange(i...i+1)
}
let permuteExperts=args.contains("--permute-experts")
args.removeAll{$0=="--permute-experts"}
if permuteExperts && expertURL==nil {fail("No expert plan for permutation")}
var poseGrid=PBRWrapper.PoseGrid.native
if let i=args.firstIndex(of:"--pose-grid") {
    guard i+1<args.count,let mode=PBRWrapper.PoseGrid(rawValue:args[i+1]) else{fail("Unknown pose grid")}
    poseGrid=mode;args.removeSubrange(i...i+1)
}
var referenceSampling=PBRWrapper.ReferenceSampling.native
if let i=args.firstIndex(of:"--reference-sampling") {
    guard i+1<args.count,let mode=PBRWrapper.ReferenceSampling(rawValue:args[i+1]) else {fail("Unknown reference sampling")}
    referenceSampling=mode;args.removeSubrange(i...i+1)
}
var reviewSteps=1
if let i=args.firstIndex(of:"--review-steps") {
    guard i+1 < args.count, let n=Int(args[i+1]), (1...10).contains(n) else {fail("--review-steps must be 1...10")}
    reviewSteps=n; args.removeSubrange(i...i+1)
}
var anchor = "front"
if let i=args.firstIndex(of:"--appearance-anchor") {
    guard i+1<args.count else {fail("--appearance-anchor needs a supplied view name")}
    anchor=args[i+1];args.removeSubrange(i...i+1)
}
let layoutPair=args.contains("--layout-pair"), profilePair=args.contains("--checkpoint-layout-pair")
let coldPair=layoutPair || profilePair
if let i=args.firstIndex(of:"--checkpoint-layout-pair") {args.remove(at:i)}
if let i=args.firstIndex(of:"--layout-pair") {args.remove(at:i)}
let surfaceDino=args.contains("--surface-dino")
if let i=args.firstIndex(of:"--surface-dino") {args.remove(at:i)}
var feedbackURL:URL?
if let i=args.firstIndex(of:"--physical-feedback") {
    guard i+1<args.count else {fail("--physical-feedback requires a directory")}
    feedbackURL=URL(fileURLWithPath:args[i+1]);args.removeSubrange(i...i+1)
}
var midpointWorker: URL?
if let i=args.firstIndex(of:"--midpoint-pair") {
    guard i+1<args.count,args[i+1].hasPrefix("/"),FileManager.default.isExecutableFile(atPath:args[i+1]) else{fail("Expected executable midpoint material reviewer")}
    midpointWorker=URL(fileURLWithPath:args[i+1]);args.removeSubrange(i...i+1)
}
let domainPair=args.contains("--domain-pair")
var domainURL:URL?
for name in ["--domain-pair","--edit-domain"] {
 if let i=args.firstIndex(of:name) {
  guard domainURL==nil,i+1<args.count else{fail("Supply one observed edit domain")}
  domainURL=URL(fileURLWithPath:args[i+1]);args.removeSubrange(i...i+1)
 }
}
var surfacePlanURL:URL?
if let i=args.firstIndex(of:"--surface-reference-plan") {
    guard i+1<args.count else {fail("--surface-reference-plan requires a directory")}
    surfacePlanURL=URL(fileURLWithPath:args[i+1]);args.removeSubrange(i...i+1)
}
var surfaceGroups = [[Int]]()
var usesSurfaceNoise = false
if args.count >= 3 && args[args.count-2] == "--surface-groups" {
    let path=args.removeLast();args.removeLast()
    surfaceGroups=try JSONDecoder().decode([[Int]].self,from:Data(contentsOf:URL(fileURLWithPath:path)))
    var used=Set<Int>()
    for g in surfaceGroups {
        guard (2...6).contains(g.count), g.allSatisfy({ (0..<24576).contains($0) }),
              Set(g.map { $0/4096 }).count == g.count,
              g.allSatisfy({ used.insert($0).inserted }) else {fail("Invalid surface noise correspondence")}
    }
    guard !surfaceGroups.isEmpty else {fail("No surface correspondences")}
    usesSurfaceNoise=true
}
func coupledNoise(_ noise:MLXArray)->MLXArray {
    if !usesSurfaceNoise {return noise}
    precondition(noise.shape == [1,2,6,64,64,4])
    let src=noise.asArray(Float.self);var dst=src
    for g in surfaceGroups {for kind in 0..<2 {for c in 0..<4 {
        let off=kind*24576*4+c
        let sum=g.reduce(Float(0)) { $0 + src[off+$1*4] }
        let scale=1/sqrt(Float(g.count+3))
        for i in g { dst[off+i*4]=(src[off+i*4]+sum)*scale }
    }}}
    return MLXArray(dst,noise.shape)
}
guard [6, 8].contains(args.count), let seed = UInt64(args[4]) else {
    fail("usage: review-decoder CAPSULE WEIGHTS NEW_OUTPUT SEED PROJECTED_ATLAS [SECOND_OUTPUT SECOND_ATLAS]")
}
if checkpointResidualNorm || normalPulsePair {
    guard !(checkpointResidualNorm && normalPulsePair), args.count==6, reviewSteps==3, checkpointDino, projectedNull, anchor=="front",
          !coldPair, !nativeStart, !rawPhotoCold, !surfaceDino, !usesSurfaceNoise, !layoutImpulse,
          expertURL==nil, solePhoto==nil, domainURL==nil, feedbackURL==nil, midpointWorker==nil,
          surfacePlanURL==nil, poseGrid == .native, referenceSampling == .native
    else {fail("Treatment requires an isolated three-step warm checkpoint profile")}
}
let cap = URL(fileURLWithPath: args[1]), weights = args[2], out = URL(fileURLWithPath: args[3])
let atlas = URL(fileURLWithPath: args[5])
let keys = ["front","left","back","right","top","bottom"]
let guideKeys = solePhoto.map{[$0]} ?? keys.filter { key in
    keys.prefix(4).contains(key) || FileManager.default.fileExists(atPath:cap.appendingPathComponent(key+".png").path)
}
if let donor=solePhoto {
    guard keys.contains(donor),anchor=="front" else{fail("Invalid canonical camera")}
    anchor=donor
}
guard guideKeys.contains(anchor) else {fail("Anchor must be one of the supplied photographs")}
if feedbackURL != nil && args.count != 6 {fail("Physical controls bind one current parent")}
let feedback=try feedbackURL.map{try PhysicalLatentFeedback(dir:$0,cap:cap,prior:atlas,keys:keys,guides:guideKeys)}
if domainURL != nil && (feedbackURL != nil || coldPair || usesSurfaceNoise || args.count != 6) {fail("Domain control requires one current warm parent; do not combine interventions")}
let domain=try domainURL.map{try PhysicalEditDomain(dir:$0,cap:cap,prior:atlas,keys:keys,guides:guideKeys)}
let midpointPair=midpointWorker != nil
if midpointPair && (domainURL != nil || feedback != nil || coldPair || surfacePlanURL != nil || usesSurfaceNoise || referenceSampling != .native || !checkpointDino || !projectedNull || reviewSteps != 6 || args.count != 6 || nativeStart || anchor != "front"){fail("Midpoint material test requires isolated six-step checkpoint profile")}
let dualRun=coldPair || domainPair || midpointPair || normalPulsePair
struct CanonicalFrameReceipt:Decodable {
    let schema:Int, donor,role,registeredSHA256,sourceSHA256:String,controls:[String:[String]],prior:[String:String]
}
var frameSHA:String?, frameRole:String?
if let donor=solePhoto {
    guard args.count==6,reviewSteps==3,!dualRun,!nativeStart,expertURL==nil,feedback==nil,domain==nil,surfacePlanURL==nil,poseGrid == .native,referenceSampling == .native,!usesSurfaceNoise,checkpointDino,projectedNull else{fail("Isolate canonical single-guide diagnostic")}
    let data=try Data(contentsOf:cap.appendingPathComponent("frame.json")),r=try JSONDecoder().decode(CanonicalFrameReceipt.self,from:data)
    func shaFile(_ u:URL)throws->String{PhysicalEditDomain.digest(try Data(contentsOf:u))}
    guard r.schema==1,r.donor==donor,["world","canonical"].contains(r.role),r.sourceSHA256.count==64,keys.filter({FileManager.default.fileExists(atPath:cap.appendingPathComponent($0+".png").path)})==[donor],try shaFile(cap.appendingPathComponent(donor+".png"))==r.registeredSHA256 else{fail("Stale donor")}
    for k in keys {
        guard try ["p","n"].map({try shaFile(cap.appendingPathComponent(k+"-"+$0+".f32"))})==r.controls[k] else{fail("Stale canonical controls")}
        for c in ["mr","albedo"] {let name=k+"-"+c+".png";guard try shaFile(atlas.appendingPathComponent(name))==r.prior[name] else{fail("Stale canonical prior")}}
    }
    frameSHA=PhysicalEditDomain.digest(data);frameRole=r.role
}
if rawPhotoCold && (!nativeStart || coldPair || !checkpointDino || !projectedNull || reviewSteps != 10 || surfacePlanURL != nil || domain != nil || feedback != nil || usesSurfaceNoise || referenceSampling != .native || args.count != 6 || anchor != "front"){fail("Raw photo oracle requires a standalone full checkpoint-profile replay of an enrolled native start")}
struct NativeStartReceipt: Decodable { let schema:Int,seed,noiseSHA256:String,files:[String:String],views:[String] }
let trace:NativeStartReceipt? = try nativeStart ? JSONDecoder().decode(NativeStartReceipt.self,from:Data(contentsOf:cap.appendingPathComponent("native-start.json"))) : nil
if let trace {
    let names=keys.flatMap{[$0+"-p.f32",$0+"-n.f32"]}+guideKeys.map{$0+".png"}
    guard (profilePair || rawPhotoCold),trace.schema==1,trace.seed==String(seed),trace.views==keys,Set(names)==Set(trace.files.keys) else{fail("Invalid initial conditioning receipt")}
    for name in names {guard try PhysicalEditDomain.digest(Data(contentsOf:cap.appendingPathComponent(name)))==trace.files[name] else {fail("Stale native source: "+name)}}
}
let orderedGuides=[anchor]+guideKeys.filter{$0 != anchor}
let surfacePlan=try surfacePlanURL.map { try SurfaceReferencePlan(directory:$0,order:orderedGuides) }
if poseGrid != .native && (dualRun || nativeStart || feedback != nil || domain != nil || referenceSampling != .native || surfacePlan != nil || !checkpointDino || !projectedNull || usesSurfaceNoise){fail("Pose grid experiment requires isolated photography profile")}
if (expertURL != nil || layoutImpulse) && (args.count != 6 || reviewSteps != (layoutImpulse ? 7 : 3) || solePhoto != nil || dualRun || nativeStart || feedback != nil || domain != nil || referenceSampling != .native || poseGrid != .native || surfacePlan != nil || !checkpointDino || !projectedNull || usesSurfaceNoise || anchor != "front"){fail("Expert intervention requires an isolated warm checkpoint profile and the registered step count")}
let experts=try expertURL.map{try SinglePhotoExperts(dir:$0,cap:cap,prior:atlas,views:keys,guides:guideKeys,permuted:permuteExperts)}
if referenceSampling != .native && (surfacePlan != nil || dualRun || domain != nil || feedback != nil) {fail("Reference sampling comparison requires isolated global attention")}
if surfaceDino && surfacePlan == nil {fail("--surface-dino requires a registered plan")}
let donors=surfaceDino ? surfacePlan!.appearanceDonors(orderedGuides) : Array(repeating:anchor,count:6)
if layoutPair && (profilePair || checkpointDino || projectedNull || !surfaceDino || donors.allSatisfy{$0==anchor} || reviewSteps != 10 || feedbackURL != nil || args.count != 6 || usesSurfaceNoise) {
    fail("--layout-pair requires 10 steps, --surface-dino, a registered plan with distinct donors, one parent and no other intervention")
}
if profilePair && (layoutPair || checkpointDino || projectedNull || surfaceDino || surfacePlan != nil || feedback != nil || args.count != 6 || usesSurfaceNoise || reviewSteps != 10) {
    fail("--checkpoint-layout-pair uses only the checkpoint photography profile vs native default on one 10-step shared initialization")
}
if dualRun && FileManager.default.fileExists(atPath:out.path) {fail("Output already exists")}
let sf:Float=0.18215;let steps=10,res=512,h=64
let (allSig,allTs)=uniPCSchedule(steps)
let ts=Array(allTs.suffix(reviewSteps)), sig=Array(allSig.suffix(reviewSteps+1))
let alpha:Float=1/sqrt(1+sig[0]*sig[0])
var requests = dualRun ? [(out.appendingPathComponent("control"),atlas),(out.appendingPathComponent("proposed"),atlas)] : [(out,atlas)]
if args.count == 8 {
    let second = URL(fileURLWithPath:args[6])
    guard second.standardizedFileURL != out.standardizedFileURL else {fail("Outputs must be distinct.")}
    requests.append((second,URL(fileURLWithPath:args[7])))
}
for (out,atlas) in requests {
guard !FileManager.default.fileExists(atPath: out.path) else { fail("Output already exists.") }
for key in keys {
    var images = ["albedo","mr"].map { atlas.appendingPathComponent(key+"-"+$0+".png") }
    if guideKeys.contains(key) { images.append(cap.appendingPathComponent(key+".png")) }
    for image in images {
        guard let source = CGImageSourceCreateWithURL(image as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [String: Any],
              let width=props[kCGImagePropertyPixelWidth as String] as? Int,let height=props[kCGImagePropertyPixelHeight as String] as? Int,
              (width==res && height==res) || (nativeStart && image.deletingLastPathComponent().standardizedFileURL.path==cap.standardizedFileURL.path && width>0 && height>0) else {
            fail("Missing or invalid 512 × 512 review input: "+image.path)
        }
    }
}
}
func raw(_ named:String)throws->MLXArray{
 let data=try Data(contentsOf:cap.appendingPathComponent(named));guard data.count==512*512*3*4 else {throw CocoaError(.fileReadCorruptFile)}
 let f=data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) };guard f.allSatisfy({$0.isFinite && $0 >= -0.00001 && $0 <= 1.00001}) else {throw CocoaError(.fileReadCorruptFile)}
 return MLXArray(f,[res,res,3])
}
let normals=try keys.map {try raw($0+"-n.f32")};let positions=try keys.map{try raw($0+"-p.f32")}
var greyPulseInputs=[MLXArray](),pulseInputSHA=[String]()
if normalPulsePair {
    // Match the native white position sentinel; a valid position in the
    // normalized bounding sphere cannot map to the (1,1,1) cube corner.
    for (n,p) in zip(normals,positions) {
        let coords=p.asArray(Float.self);var v=n.asArray(Float.self);var missing=0
        for i in stride(from:0,to:v.count,by:3) where coords[i]==1 && coords[i+1]==1 && coords[i+2]==1 {
            guard v[i]==1 && v[i+1]==1 && v[i+2]==1 else {fail("Expected white native control background")}
            v[i]=127.0/255;v[i+1]=v[i];v[i+2]=v[i];missing+=1
        }
        guard missing>0 && missing<res*res else{fail("Invalid pulse geometry")}
        pulseInputSHA.append(v.withUnsafeBytes{PhysicalEditDomain.digest(Data($0))})
        greyPulseInputs.append(MLXArray(v,[res,res,3]))
    }
}
if checkInputs { if normalPulsePair {print("normalBackground=gray-only-at-199 pair=shared-warm")}; if checkpointResidualNorm {print("pbrResidualEpsilon=1e-5 passes=reference,main")}; if let domain {print("domainUV=\(domain.writable) paired=\(domainPair)")}; print("dinoPixels=\(checkpointDino ? 224 : 518) projectedNull=\(projectedNull)"); if coldPair {print("initialization=seeded-normal pair=shared-noise")};if let feedback {print("physicalTiles="+String(feedback.tiles.count))};print("guides="+guideKeys.joined(separator:",")+" outputs="+keys.joined(separator:",")); print("steps="+ts.map(String.init).joined(separator:",")+" sigma="+String(sig[0])+" alpha="+String(alpha)); if surfaceDino {print("dinoDonors="+donors.joined(separator:","))}; print("anchor="+anchor+" conditioningOrder="+orderedGuides.joined(separator:",")); exit(0) }
let vae=PaintVAE(W(try Weights.loadTorch("\(weights)/hunyuan3d-paint-v2-0/vae/diffusion_pytorch_model.safetensors",renames:[(".to_out.0.",".to_out.")])))
let (mainW,dualW)=Weights.splitPBR(try Weights.loadTorch("\(weights)/hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.safetensors"))
var wrap=PBRWrapper(main:mainW,dual:dualW,nPbr:2);wrap.surfaceReferencePlan=surfacePlan;wrap.checkpointResidualNorm=checkpointResidualNorm;let dino=Dinov2(W(try Weights.loadTorch("\(weights)/dinov2-giant/model.safetensors")))
func enc(_ imgs:[MLXArray])->MLXArray {vae.encodeMean(stacked(imgs)*2-1)*sf}
let nl=enc(normals).expandedDimensions(axis:0),pl=enc(positions).expandedDimensions(axis:0)
let pulseNormal=normalPulsePair ? enc(greyPulseInputs).expandedDimensions(axis:0) : nil
let p: [String:String]=Dictionary(uniqueKeysWithValues:guideKeys.dropFirst().map{($0,cap.appendingPathComponent($0+".png").path)})
let fr=cap.appendingPathComponent("front.png").path
let rl:MLXArray
if let donor=solePhoto {rl=enc([prepRGB(cap.appendingPathComponent(donor+".png").path,res)]).expandedDimensions(axis:0)} else if rawPhotoCold {
    let source=orderedGuides.map{ name in
        let image=enc([ImageX.checkpointPhoto512(cap.appendingPathComponent(name+".png").path)])
        eval(image);return image
    }
    rl=concatenated(source,axis:0).expandedDimensions(axis:0)
} else if anchor=="front" {
    rl=PBRWrapper.referenceLatents(front:fr,additional:p,size:res,encode:enc)
} else {
    // All authentic references still enter once. Only the anchor gets the full
    // dual-UNet token sequence + DINO; no geometry channels or photos are rotated.
    let z=orderedGuides.map{ name in
        let image=enc([prepRGB(cap.appendingPathComponent(name+".png").path,res)])
        eval(image);return image
    }
    rl=concatenated(z,axis:0).expandedDimensions(axis:0)
}
func appearance(_ key:String)->MLXArray {let path=cap.appendingPathComponent(key+".png").path;return checkpointDino ? ImageX.checkpointDinoRGB(path,fromRawPhoto:rawPhotoCold) : prepRGB(path,518)}
let ds=dino(imagenetNorm(appearance(anchor)).expandedDimensions(axis:0));let pm=stacked(positions).expandedDimensions(axis:0);eval(nl,pl,rl,ds)
let (ced,dt,rope)=wrap.prepare(refLat:rl,dinoHidden:ds,posmap:pm,H:h,nGen:6,referenceSampling:referenceSampling,poseGrid:poseGrid);let dz=projectedNull ? PBRWrapper.imageProj(zeros(ds.shape),mainW,"image_proj_model_dino") : zeros(dt.shape)
// Each conditional prediction sees exactly one front-style full-resolution RA
// stream and DINO from that same image. All six target views are still coupled.
var individual=[([String:MLXArray],MLXArray)]()
if experts != nil {
    for (j,key) in orderedGuides.enumerated() {
        let hidden=key==anchor ? ds : dino(imagenetNorm(appearance(key)).expandedDimensions(axis:0))
        let (bank,tokens,_)=wrap.prepare(refLat:rl[0...,j..<(j+1)],dinoHidden:hidden,posmap:pm,H:h,nGen:6)
        eval(Array(bank.values)+[tokens]);individual.append((bank,tokens));MLX.Memory.clearCache()
    }
}
let conditionalDino:MLXArray
if surfaceDino && donors.contains(where:{$0 != anchor}) {
    var tokens=[anchor:dt]
    for k in orderedGuides where tokens[k]==nil && donors.contains(k) {
        let hs=dino(imagenetNorm(appearance(k)).expandedDimensions(axis:0))
        let z=PBRWrapper.imageProj(hs,mainW,"image_proj_model_dino");eval(z);tokens[k]=z
    }
    let a=stacked(donors.map{tokens[$0]!},axis:1)
    let m=broadcast(dt.expandedDimensions(axis:1),to:a.shape)
    conditionalDino=stacked([a,m],axis:1);eval(conditionalDino)
} else {conditionalDino=dt}
// Cold causal pair: same genuine RA bank, anchor, geometry, Gaussian and
// schedule; only the photo encoder contract and its unconditional input change.
var profileTokens:MLXArray?,profileZero:MLXArray?
if profilePair {
    let hidden=dino(imagenetNorm(ImageX.checkpointDinoRGB(cap.appendingPathComponent(anchor+".png").path)).expandedDimensions(axis:0))
    profileTokens=PBRWrapper.imageProj(hidden,mainW,"image_proj_model_dino")
    profileZero=PBRWrapper.imageProj(zeros(hidden.shape),mainW,"image_proj_model_dino")
    eval(profileTokens!,profileZero!)
}
var sharedInitial:MLXArray?;var noiseDigest:String?
if dualRun || rawPhotoCold {
    if dualRun {try FileManager.default.createDirectory(at:out,withIntermediateDirectories:false)}
    MLXRandom.seed(seed);let noise=MLXRandom.normal([1,2,6,h,h,4]);eval(noise);sharedInitial=noise
    noiseDigest=noise.asArray(Float.self).withUnsafeBytes{SHA256.hash(data:Data($0)).map{String(format:"%02x",$0)}.joined()}
}
if let trace {guard trace.noiseSHA256==noiseDigest else{fail("Cold pair did not reproduce native initial Gaussian")}}
let pairRoot=out
var pulsePrefix:String?,pulseControlVelocity:String?
var intermediateDomain:PhysicalEditDomain?, intermediateState:String?
let mrOnlyLock=MLXArray([Float(1),0],[1,2,1,1,1,1])
for (out,atlas) in requests {
// Do not invent a treated arm after a physically unconfirmed midpoint.
if midpointPair && out.lastPathComponent=="proposed" && intermediateDomain==nil {break}
// Initialize the requested suffix from the actual atlas at its first noise level.
let priors=["albedo","mr"].map { kind in enc(keys.map { key in prepRGB(atlas.appendingPathComponent(key+"-"+kind+".png").path,512) }) }
let clean=stacked(priors).expandedDimensions(axis:0)
let sched=UniPCScheduler(sigmas:sig,timesteps:ts);MLXRandom.seed(seed);let initialNoise=sharedInitial ?? coupledNoise(MLXRandom.normal(clean.shape));var lat=(coldPair || rawPhotoCold) ? initialNoise : alpha*clean+(alpha*sig[0])*initialNoise
let isLayoutControl=coldPair && out.lastPathComponent=="control"
let usesProfilePairArm=profilePair && !isLayoutControl
let applyDomain=domain != nil && (!domainPair || out.lastPathComponent=="proposed")
let condAppearance=usesProfilePairArm ? profileTokens! : (isLayoutControl ? dt : conditionalDino)
let nullAppearance=usesProfilePairArm ? profileZero! : dz
try FileManager.default.createDirectory(at:out,withIntermediateDirectories:false)
for comp in 0..<2 {let img=clip((vae.decode(clean[0,comp]/sf)+1)/2,min:0,max:1)
 for (i,key) in keys.enumerated(){try pngData(img[i])!.write(to:out.appendingPathComponent(key+(comp==0 ? "-vae-albedo.png":"-vae-mr.png")),options:.withoutOverwriting)}}
print((coldPair || rawPhotoCold) ? "Inicio desde ruido compartido; pasos" : "Inicio desde atlas; pasos",ts,"alpha",alpha);fflush(stdout)
let frameNoise=solePhoto != nil ? initialNoise.asArray(Float.self).withUnsafeBytes{PhysicalEditDomain.digest(Data($0))} : nil
var feedbackTrace=[[String:Any]](),expertTrace=[[String:Any]](),impulseReceipt=[String:Any]()
var pulseTrace=[String:Any]()
for (i,t) in ts.enumerated(){
let usePulse=normalPulsePair && out.lastPathComponent=="proposed" && t==199
let stepNormals=usePulse ? pulseNormal! : nl
let tt=MLXArray(Array(repeating:Float(t),count:12));let vc=wrap.predict(lat,tt,normalLat:stepNormals,positionLat:pl,ced:ced,dino:condAppearance,rope:rope,mvaScale:1,refScale:1);let vu=wrap.predict(lat,tt,normalLat:stepNormals,positionLat:pl,ced:nil,dino:nullAppearance,rope:rope,mvaScale:1,refScale:0);var velocity=vu+3*(vc-vu)
if normalPulsePair && t==199 {
    let state=lat.asArray(Float.self).withUnsafeBytes{PhysicalEditDomain.digest(Data($0))}
    let vel=velocity.asArray(Float.self).withUnsafeBytes{PhysicalEditDomain.digest(Data($0))}
    if usePulse {guard pulsePrefix==state && pulseControlVelocity != vel else{fail("Invalid isolated normal impulse")}}
    else {pulsePrefix=state;pulseControlVelocity=vel}
    pulseTrace=["t":t,"state":state,"velocity":vel,"role":out.lastPathComponent,"changedNormals":usePulse]
}
if layoutImpulse && i==0 {
    precondition(t==699)
    func shaTensor(_ x:MLXArray)->String {x.asArray(Float.self).withUnsafeBytes{PhysicalEditDomain.digest(Data($0))}}
    impulseReceipt=["step":t,"state":shaTensor(lat),"baseVelocity":shaTensor(velocity),"role":expertURL==nil ? "joint-control" : (permuteExperts ? "permuted" : "registered")]
}
if let experts, !layoutImpulse || i==0 {
    let base=vc[0...,0];var change=zeros(base.shape)
    for (j,ei) in experts.donorIndices.enumerated() {
        let (bank,token)=individual[ei]
        let one=wrap.predict(lat,tt,normalLat:stepNormals,positionLat:pl,ced:bank,dino:token,rope:rope,mvaScale:1,refScale:1)
        change=change+experts.weights[j]*(one[0...,0]-base);eval(change);MLX.Memory.clearCache()
    }
    let digestTensor:(MLXArray)->String={x in x.asArray(Float.self).withUnsafeBytes{PhysicalEditDomain.digest(Data($0))}}
    let rms=sqrt(mean(change*change)).item(Float.self)
    guard rms.isFinite else{fail("Invalid expert velocity")}
    expertTrace.append(["step":t,"state":digestTensor(lat),"baseVelocity":digestTensor(velocity),"delta":digestTensor(change),"deltaRMS":rms])
    velocity=stacked([velocity[0...,0]+3*change,velocity[0...,1]],axis:1)
}
if let feedback {velocity=feedback.update(velocity,sample:lat,clean:clean,sigma:sig[i],vae:vae,step:t,trace:&feedbackTrace)};if let worker=midpointWorker, i==2 {
    let dir=pairRoot.appendingPathComponent("midpoint"),reply=dir.appendingPathComponent("domain")
    let state=lat.asArray(Float.self).withUnsafeBytes{PhysicalEditDomain.digest(Data($0))}
    let vel=velocity.asArray(Float.self).withUnsafeBytes{PhysicalEditDomain.digest(Data($0))}
    if out.lastPathComponent=="control" {
        intermediateState=state+vel
        try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:false)
        let a:Float=1/sqrt(1+sig[i]*sig[i])
        let x0=a*lat[0,0]-(a*sig[i])*velocity[0,0]
        let predicted=clip((vae.decode(x0/sf)+1)/2,min:0,max:1)
        for (j,key) in keys.enumerated(){try pngData(predicted[j])!.write(to:dir.appendingPathComponent(key+"-albedo.png"),options:.withoutOverwriting)}
        let record:[String:Any]=["step":t,"sigma":sig[i],"state":state,"velocity":vel,"noise":noiseDigest!]
        try JSONSerialization.data(withJSONObject:record).write(to:dir.appendingPathComponent("state.json"),options:.withoutOverwriting)
        MLX.Memory.clearCache()
        let child=Process();child.executableURL=worker;child.arguments=[dir.path,out.path,cap.path,atlas.path,reply.path]
        try child.run();child.waitUntilExit();guard child.terminationStatus==0 else{fail("Physical midpoint reviewer failed")}
        let d=try JSONSerialization.jsonObject(with:Data(contentsOf:dir.appendingPathComponent("decision.json"))) as? [String:Any]
        guard d?["state"] as? String==state,d?["velocity"] as? String==vel,let accept=d?["continue"] as? Bool else{fail("Unbound midpoint decision")}
        if accept {let region=try PhysicalEditDomain(dir:reply,cap:cap,prior:atlas,keys:keys,guides:guideKeys)
            guard d?["plan"] as? String==region.planHash else{fail("Stale midpoint mask")};intermediateDomain=region}
    } else {guard intermediateState==state+vel else{fail("Midpoint control and treatment diverged before intervention")}}
}
lat=sched.step(velocity,t,lat)
if midpointPair {
    let local=out.lastPathComponent=="proposed" && i>=2
    lat=PhysicalEditDomain.constrain(lat,clean:clean,noise:initialNoise,sigma:sig[i+1],mask:local ? intermediateDomain!.mask : mrOnlyLock)
}
if applyDomain {lat=PhysicalEditDomain.constrain(lat,clean:clean,noise:initialNoise,sigma:sig[i+1],mask:domain!.mask)};eval(lat);MLX.Memory.clearCache();print("PBR crop \(i+1)/\(ts.count)");fflush(stdout)}
for comp in 0..<2 {let img=clip((vae.decode(lat[0,comp]/sf)+1)/2,min:0,max:1)
 for (i,key) in keys.enumerated(){guard let png=pngData(img[i]) else{throw CocoaError(.fileWriteUnknown)};try png.write(to:out.appendingPathComponent(key+(comp==0 ? "-albedo.png":"-mr.png")),options:.withoutOverwriting)}
}

// Consumers must ignore incomplete attempts. Never substitute output folders for the atlas.
var manifest: [String: Any] = ["schema": 1, "views": keys, "seed": String(seed),
                                "guideViews":guideKeys,"appearanceAnchor":anchor,"conditioningOrder":orderedGuides, "guideResolution": res, "steps": ts, "reviewSteps": reviewSteps, "initialSigma":sig[0], "initialAlpha":alpha,
                                "classifierFreeGuidance": 3, "outputs": keys.flatMap { key in
                                    ["albedo","mr","vae-albedo","vae-mr"].map { key+"-"+$0+".png" }
                                }]
if normalPulsePair {manifest["normalBackgroundImpulse"]=pulseTrace;manifest["candidateNormalSHA256s"]=pulseInputSHA;manifest["noiseSHA256"]=noiseDigest!}
if wrap.checkpointResidualNorm {manifest["pbrResidualEpsilon"]=1e-5;manifest["pbrResidualPasses"]=["reference","main"]}
if let frameSHA {manifest["canonicalFrameSHA256"]=frameSHA;manifest["canonicalRole"]=frameRole!;manifest["noiseSHA256"]=frameNoise!}
if layoutImpulse {manifest["layoutImpulse"]=impulseReceipt}
if let experts {manifest["expertTrace"]=expertTrace;manifest["expertPlanSHA256"]=experts.sha;manifest["expertActive"]=experts.active;manifest["expertDonorOrder"]=experts.donorIndices.map{orderedGuides[$0]};manifest["expertOperation"]="single-photo-joint-six-view-albedo-velocity-v1"}
if poseGrid != .native {manifest["poseGrid"]=poseGrid.rawValue; manifest["ropePositionsSHA256"]=PhysicalEditDomain.digest(pm.asArray(Float.self).withUnsafeBytes{Data($0)})}
if referenceSampling != .native {manifest["referenceSampling"]=referenceSampling.rawValue;manifest["referenceBankLengths"]=Dictionary(uniqueKeysWithValues:ced.map{($0.key,$0.value.dim(1))})}
if let surfacePlan {manifest["surfaceReferenceValueLayout"]="trained-packed-heads-v1";manifest["surfaceReferenceActiveRows"]=Dictionary(uniqueKeysWithValues:surfacePlan.byQueryTokens.map{(String($0.key),$0.value.rows.count)})}
if coldPair {manifest["initialization"]="seeded-normal";manifest["noiseSHA256"]=noiseDigest!;manifest["layoutRole"]=isLayoutControl ? "control" : "proposed"}
manifest["dinoInputPixels"]=(checkpointDino || usesProfilePairArm) ? 224 : 518;manifest["dinoTokenCount"]=condAppearance.dim(-2)/4;manifest["projectedNullDino"]=projectedNull || usesProfilePairArm
if projectedNull || usesProfilePairArm {manifest["nullDinoRMS"]=sqrt(mean(square(nullAppearance))).item(Float.self)}
if rawPhotoCold {manifest["initialization"]="seeded-normal";manifest["noiseSHA256"]=noiseDigest!;manifest["photoPipeline"]="pillow-rgba512-white-v1"}
if nativeStart {manifest["nativeStartSHA256"]=PhysicalEditDomain.digest(try Data(contentsOf:cap.appendingPathComponent("native-start.json")))}
if profilePair {manifest["layoutIntervention"]="checkpoint-photography-only"}
if midpointPair {
    manifest["midpointRole"]=out.lastPathComponent;manifest["noiseSHA256"]=noiseDigest!;manifest["midpointPrefixSHA256s"]=intermediateState
    if let intermediateDomain {manifest["midpointPlanSHA256"]=intermediateDomain.planHash}
    let mask=out.lastPathComponent=="proposed" ? intermediateDomain!.mask : mrOnlyLock
    let error=max(MLX.where(mask .== 0,abs(lat-clean),zeros(lat.shape))).item(Float.self)
    guard error==0 else{fail("Midpoint trajectory did not preserve protected latent")};manifest["midpointProtectedMaxError"]=error
}
if let domain {
    manifest["domainPlanSHA256"]=domain.planHash;manifest["domainApplied"]=applyDomain
    manifest["domainWrittenUVCount"]=domain.writable
    if domainPair {manifest["initialization"]="shared-warm-parent";manifest["noiseSHA256"]=noiseDigest!;manifest["domainRole"]=out.lastPathComponent}
    if applyDomain {
        let outside=MLX.where(domain.mask .== 0,abs(lat-clean),zeros(lat.shape))
        let error=max(outside).item(Float.self)
        guard error==0 else {fail("Final state changed protected domain")}
        manifest["domainProtectedLatentMaxError"]=error
    }
}
if feedback != nil {manifest["physicalFeedback"]=feedbackTrace}
if surfaceDino && !isLayoutControl {manifest["surfaceDinoAlbedoDonors"]=donors;manifest["surfaceDinoMRAnchor"]=anchor}
if usesSurfaceNoise {manifest["surfaceNoiseGroupCount"]=surfaceGroups.count}
try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys, .prettyPrinted])
    .write(to: out.appendingPathComponent("proposal.json"), options: .withoutOverwriting)
}
