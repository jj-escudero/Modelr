import Foundation
import MLX
@testable import HunyuanPaintMLX
let a=CommandLine.arguments,o=URL(fileURLWithPath:a[1]),vae=PaintVAE(W(try Weights.loadTorch(a[2],renames:[(".to_out.0.",".to_out.")])))
let z0=vae.encodeMean(zeros([1,512,512,3]))*Float(0.18215);eval(z0)
for line in try String(contentsOf:o.appendingPathComponent("lista.txt"),encoding:.utf8).split(separator:"\n"){
 let f=URL(fileURLWithPath:String(line)),b=try Data(contentsOf:f);precondition(b.count==512*512*3*4)
 let x=MLXArray(b.withUnsafeBytes{Array($0.bindMemory(to:Float.self))},[1,512,512,3])
 let gate=(mean(abs(x-0.5).reshaped([1,64,8,64,8,3]),axes:[2,4,5]) .> 0.003).expandedDimensions(axis:3)
 let z=(vae.encodeMean(x*2-1)*Float(0.18215)-z0)*gate.asType(.float32)
 try z.asArray(Float.self).withUnsafeBytes{try Data($0).write(to:f.deletingPathExtension().appendingPathExtension("z32"),options:.withoutOverwriting)}
 print(f.lastPathComponent);fflush(stdout);MLX.Memory.clearCache()
}
