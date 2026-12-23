import Foundation
import MLX
@testable import HunyuanPaintMLX
let a=CommandLine.arguments, oracle=URL(fileURLWithPath:a[1]),cap=URL(fileURLWithPath:a[2])
func read(_ name:String)throws->[Float]{try Data(contentsOf:oracle.appendingPathComponent(name)).withUnsafeBytes{Array($0.bindMemory(to:Float.self))}}
try Device.withDefaultDevice(.cpu) {
 let sub=W(try Weights.loadTorch(oracle.appendingPathComponent("subset.safetensors").path))
 func check(_ actual:MLXArray,_ name:String,_ bound:Float)throws{
  let expected=try read(name),v=actual.asArray(Float.self);precondition(v.count==expected.count)
  let d=zip(v,expected).map{abs($0-$1)},m=d.max()!,avg=d.reduce(0,+)/Float(d.count);print(name,"mean",avg,"max",m);precondition(m<bound)
 }
 try check(Dinov2.positionTable(sub.a("table"),side:16),"position.f32",0.00005)
 try check(PBRWrapper.imageProj(zeros([1,1,1536]),sub,"d"),"null.f32",0.00005)
 for k in ["front","left","back","right","top","bottom"] where FileManager.default.fileExists(atPath:oracle.appendingPathComponent(k+".f32").path) {
  try check(imagenetNorm(ImageX.checkpointDinoRGB(cap.appendingPathComponent(k+".png").path)),k+".f32",0.018)
 }
}
