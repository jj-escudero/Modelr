import Foundation

/// CPU-only validation of absolute indices in the actual (post-pooling) condition bank.
struct SurfaceReferencePlan {
    struct Manifest: Decodable {
        let schema, k: Int
        let grids: [Int]
        let controls, conditioningOrder: [String]
    }
    struct Grid {
        let tokens: Int
        let rows, indices: [Int32]   // only nonzero-confidence query rows, four taps each
        let logWeights, confidence: [Float]
    }
    let byQueryTokens: [Int:Grid] // six flattened control views
    static let controls=["front","left","back","right","top","bottom"]
    /// One appearance donor per generated control, based only on native surface
    /// observations. Ambiguous, sparse or disagreeing scales keep the anchor.
    func appearanceDonors(_ order: [String]) -> [String] {
        let winners: [[Int?]] = [32,64].map { g in
            let grid=byQueryTokens[6*g*g]!
            var mass=Array(repeating:Array(repeating:Float(0),count:order.count),count:6)
            for (i,r) in grid.rows.enumerated() {
                let v=Int(r)/(g*g), weights=(0..<4).map { exp(grid.logWeights[4*i+$0]) }
                let total=weights.reduce(0,+)
                for j in 0..<4 where weights[j]>0 {
                    let t=Int(grid.indices[4*i+j]), k=t<g*g ? 0 : 1+(t-g*g)/((g/2)*(g/2))
                    mass[v][k] += grid.confidence[i]*weights[j]/total
                }
            }
            return mass.map { row -> Int? in
                let keys=row.indices.sorted { row[$0]>row[$1] }
                guard row[keys[0]] >= Float(g*g)*0.01, row[keys[0]] > 1.5*row[keys[1]] else {return nil}
                return keys[0]
            }
        }
        return (0..<6).map { i in
            if let a=winners[0][i],winners[1][i]==a {return order[a]}
            return order[0]
        }
    }
    init(directory:URL, order:[String]) throws {
        func bad(_ message:String)->NSError {NSError(domain:"SurfaceReferencePlan",code:1,userInfo:[NSLocalizedDescriptionKey:message])}
        let m=try JSONDecoder().decode(Manifest.self,from:Data(contentsOf:directory.appendingPathComponent("plan.json")))
        guard m.schema==1,m.k==4,m.grids==[8,16,32,64], m.controls==Self.controls,
              m.conditioningOrder==order,Set(order).count==order.count,
              Set(Self.controls.prefix(4)).isSubset(of:Set(order)),Set(order).isSubset(of:Set(Self.controls))
        else {throw bad("Plan does not match registered controls, guides or token layout")}
        func words(_ name:String,_ count:Int) throws -> [UInt32] {
            let f=try FileHandle(forReadingFrom:directory.appendingPathComponent(name));defer{try? f.close()}
            guard try f.seekToEnd()==UInt64(count*4) else {throw bad("Wrong payload size: "+name)}
            try f.seek(toOffset:0)
            guard let d=try f.readToEnd(),d.count==count*4 else {throw bad("Short read: "+name)}
            return d.withUnsafeBytes { r in (0..<count).map {UInt32(littleEndian:r.loadUnaligned(fromByteOffset:$0*4,as:UInt32.self))} }
        }
        var result=[Int:Grid]()
        for g in m.grids {
            let n=6*g*g,tokens=g*g+(order.count-1)*(g>=16 ? (g/2)*(g/2) : g*g)
            let ids=try words("\(g)-indices.i32",n*4).map(Int32.init(bitPattern:))
            let weights=try words("\(g)-weights.f32",n*4).map(Float.init(bitPattern:))
            let conf=try words("\(g)-confidence.f32",n).map(Float.init(bitPattern:))
            var rows=[Int32](),index=[Int32](),lw=[Float](),confidence=[Float]()
            for i in 0..<n {
                guard conf[i].isFinite,(0...1).contains(conf[i]) else {throw bad("Invalid confidence")}
                var any=false
                for j in i*4..<i*4+4 {
                    guard weights[j].isFinite,weights[j]>=0,ids[j]>=0,ids[j]<Int32(tokens),
                          weights[j]>0 || ids[j]==0 else {throw bad("Invalid index, padding or reference weight")}
                    any = any || weights[j]>0
                }
                if conf[i]>0 {
                    guard any else {throw bad("Active query without support")}
                    rows.append(Int32(i));confidence.append(conf[i])
                    for j in i*4..<i*4+4 {
                        index.append(ids[j]);lw.append(weights[j]>0 ? log(weights[j]) : -.infinity)
                    }
                }
            }
            result[n]=Grid(tokens:tokens,rows:rows,indices:index,logWeights:lw,confidence:confidence)
        }
        byQueryTokens=result
    }
}
