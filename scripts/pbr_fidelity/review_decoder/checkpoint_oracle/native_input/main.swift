import Foundation
import MLX
@testable import HunyuanPaintMLX
// Dump raw model inputs for comparison against an independent Pillow/HF oracle,
// never change a source photograph or infer an improved material from this test.
let args=CommandLine.arguments,dest=URL(fileURLWithPath:args[2])
try Device.withDefaultDevice(.cpu) {
    let correct=args.count>3 && args[3]=="--faithful"
    for (name,array) in [("vae",correct ? ImageX.checkpointPhoto512(args[1]) : prepRGB(args[1],512)),("dino",ImageX.checkpointDinoRGB(args[1],fromRawPhoto:correct))] {
        let v=array.asArray(Float.self).map{UInt8(clamping:Int(($0*255).rounded()))}
        try Data(v).write(to:dest.appendingPathComponent(name+".rgb"),options:.withoutOverwriting)
    }
}
