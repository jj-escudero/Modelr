import Foundation
import MLX
@testable import HunyuanPaintMLX
let a=CommandLine.arguments
try Device.withDefaultDevice(.cpu) {
 let model=Dinov2(W(try Weights.loadTorch(a[1]))),p=ImageX.checkpointDinoRGB(a[2])
 let v=model(imagenetNorm(p).expandedDimensions(axis:0)).asArray(Float.self)
 let ref=try Data(contentsOf:URL(fileURLWithPath:a[3])).withUnsafeBytes{Array($0.bindMemory(to:Float.self))}
 precondition(v.count==257*1536 && v.count==ref.count)
 var dot=0.0,na=0.0,nb=0.0,mx=0.0,sq=0.0
 for (x,y) in zip(v.map(Double.init),ref.map(Double.init)){dot+=x*y;na+=x*x;nb+=y*y;mx=max(mx,abs(x-y));sq+=(x-y)*(x-y)}
 let cos=dot/sqrt(na*nb),r=sqrt(sq/Double(v.count))
 print("tokens=257 channels=1536 cosine=\(cos) rmse=\(r) max=\(mx)")
 precondition(cos>0.99999 && r<0.003)
}
