import Foundation
import MLX
@testable import HunyuanPaintMLX
let dir=URL(fileURLWithPath:CommandLine.arguments[1])
func file(_ s:String)throws->Data{try Data(contentsOf:dir.appendingPathComponent(s))}
func ints(_ s:String)throws->[Int32]{try file(s).withUnsafeBytes{Array($0.bindMemory(to:Int32.self))}}
let positions=try file("positions.f32").withUnsafeBytes{Array($0.bindMemory(to:Float.self))}
try Device.withDefaultDevice(.cpu) {
    var report=[String:[String:[String:Any]]]()
    for tag in ["raw","byte"] {
        let pixel=tag=="byte" ? positions.map{Float(Int($0*255))/255} : positions
        let x=MLXArray(pixel,[1,6,512,512,3])
        var rows=[String:[String:Any]]()
        for g in [64,32,16,8] {
            let ref=try ints(tag+String(g)+".i32")
            let a=PBRWrapper.voxelIndices(x,gridRes:g,voxelRes:8*g).asArray(Int32.self)
            let b=PBRWrapper.checkpointVoxelIndices(x,gridRes:g,voxelRes:8*g,afterFirst:g != 64).asArray(Int32.self)
            func compare(_ v:[Int32])->[String:Int]{
                var bad=0,peak=0,total=0
                for i in stride(from:0,to:ref.count,by:3){
                    let m=(0..<3).map{abs(Int(v[i+$0]-ref[i+$0]))}.max()!
                    if m>0 {bad+=1};peak=max(peak,m);total+=m
                }
                return ["bad_cells":bad,"max_axis":peak,"sum_max_axis":total,"all_cells":ref.count/3]
            }
            rows[String(g)]=["legacy":compare(a),"checkpoint":compare(b)]
        }
        report[tag]=rows
    }
    try JSONSerialization.data(withJSONObject:report,options:[.prettyPrinted,.sortedKeys]).write(to:dir.appendingPathComponent("swift.json"),options:.withoutOverwriting)
}
