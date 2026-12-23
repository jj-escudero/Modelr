import Foundation
import MLX
// Compile together with the production Scheduler.swift. No ML model or GPU.
precondition(CommandLine.arguments.count==2)
try Device.withDefaultDevice(.cpu) {
    var rows=[String:Any]()
    for n in 4...30 {
        let (sig,ts)=uniPCSchedule(n)
        var row:[String:Any]=["sigmas":sig,"timesteps":ts]
        for (key,times,ss) in [("complete",ts,sig),("last3",Array(ts.suffix(3)),Array(sig.suffix(4)))] {
            let scheduler=UniPCScheduler(sigmas:ss,timesteps:times)
            let input=MLXArray([Float(-1.3),-0.8,0.2,0.4,1.3,1.55],[2,3]);var x=input;var trace=[[Float]]()
            for (i,t) in times.enumerated() {
                let v=Float(0.13)*x+Float(t)*Float(0.0007)+Float(i)*Float(0.003)*input
                x=scheduler.step(v,t,x);trace.append(x.asArray(Float.self))
            }
            row[key]=trace
        }
        rows[String(n)]=row
    }
    try JSONSerialization.data(withJSONObject:rows).write(to:URL(fileURLWithPath:CommandLine.arguments[1]),options:.withoutOverwriting)
}
