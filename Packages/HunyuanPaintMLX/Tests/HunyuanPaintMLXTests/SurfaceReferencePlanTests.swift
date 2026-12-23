import Foundation
import XCTest
import MLX
@testable import HunyuanPaintMLX

final class SurfaceReferencePlanTests:XCTestCase {
    func testCheckpointPoseReductionAndBackgroundAcrossScales() {
        Device.withDefaultDevice(.cpu) {
            let foreground:[Float]=[0.25,0.5,0.75]
            func grid(_ pixels:[Float], _ later:Bool)->[Int32] {
                PBRWrapper.checkpointVoxelIndices(MLXArray(pixels,[1,1,64,64,3]),
                    gridRes:1,voxelRes:64,afterFirst:later).asArray(Int32.self)
            }
            let half=Array(repeating:foreground,count:2048).flatMap{$0}
            let mixed=half+Array(repeating:[Float(1),0.125,0.625],count:2048).flatMap{$0}
            XCTAssertEqual(grid(half+half,false),[16,32,47])
            XCTAssertEqual(grid(mixed,false),[16,32,47])
            XCTAssertEqual(grid(mixed,true),[8,16,24])
        }
    }
    let order=["right","front","left","back"]
    func fixture() throws -> URL {
        let d=FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at:d,withIntermediateDirectories:false)
        let m:[String:Any]=["schema":1,"controls":SurfaceReferencePlan.controls,"conditioningOrder":order,"grids":[8,16,32,64],"k":4]
        try JSONSerialization.data(withJSONObject:m).write(to:d.appendingPathComponent("plan.json"))
        for g in [8,16,32,64] {
            let n=6*g*g
            var i=[Int32](repeating:0,count:n*4),w=[Float](repeating:0,count:n*4),c=[Float](repeating:0,count:n)
            for row in [1,n-1] {
                c[row]=row==1 ? 1:0.5
                i[row*4]=8;i[row*4+1]=12;w[row*4]=1;w[row*4+1]=3
            }
            try i.withUnsafeBytes {try Data($0).write(to:d.appendingPathComponent("\(g)-indices.i32"))}
            try w.withUnsafeBytes {try Data($0).write(to:d.appendingPathComponent("\(g)-weights.f32"))}
            try c.withUnsafeBytes {try Data($0).write(to:d.appendingPathComponent("\(g)-confidence.f32"))}
        }
        return d
    }
    func testPlanOrderPoolingAndInvalidData() throws {
        let d=try fixture();defer{try? FileManager.default.removeItem(at:d)}
        func load() throws -> SurfaceReferencePlan {try SurfaceReferencePlan(directory:d,order:order)}
        let plan=try load()
        for g in [8,16,32,64] {
            XCTAssertEqual(plan.byQueryTokens[6*g*g]?.tokens,g*g+3*(g<16 ? g*g:g*g/4))
        }
        XCTAssertThrowsError(try SurfaceReferencePlan(directory:d,order:["front","left","back","right"]))
        func corrupt(_ name:String,_ index:Int,_ bits:UInt32) throws {
            let u=d.appendingPathComponent(name),orig=try Data(contentsOf:u)
            var bytes=orig, value=bits.littleEndian
            bytes.replaceSubrange(index*4..<index*4+4,with:withUnsafeBytes(of:&value){Data($0)})
            try bytes.write(to:u);XCTAssertThrowsError(try load());try orig.write(to:u)
        }
        try corrupt("16-indices.i32",4,448) // g=16: 256+3*64, first out-of-range token
        try corrupt("8-indices.i32",0,2) // padding weight zero requires index zero
        try corrupt("8-weights.f32",4,Float.nan.bitPattern)
        try corrupt("8-confidence.f32",0,Float(1).bitPattern) // active row without donors
        try Data().write(to:d.appendingPathComponent("64-confidence.f32"));XCTAssertThrowsError(try load())
    }
    func testConditionalAlbedoAndUnchangedMRonCPU() throws {
        let d=try fixture();defer{try? FileManager.default.removeItem(at:d)}
        let plan=try SurfaceReferencePlan(directory:d,order:order)
        Device.withDefaultDevice(.cpu) {
            let p="fixture",base=p+".attn_refview.",eye=MLXArray([Float(1),0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],[4,4])
            let w=W([base+"to_q.weight":eye,base+"to_k.weight":eye,base+"to_v.weight":eye,
                     base+"to_out.0.weight":eye*2,base+"to_out.0.bias":MLXArray([Float](repeating:0.4,count:4)),
                     base+"processor.to_v_mr.weight":-eye,base+"processor.to_out_mr.0.weight":eye])
            let n=6*64
            let q=broadcast(MLXArray([Float(1),0,0,1],[1,1,4]),to:[1,n,4])
            var tokens=[Float](repeating:0,count:256*4)
            let a:[Float]=[2,0,1,0], b:[Float]=[0,1,0,2]
            tokens.replaceSubrange(32..<36,with:a);tokens.replaceSubrange(48..<52,with:b)
            let cond=MLXArray(tokens,[1,256,4]), s=Float(1)/sqrt(2)
            let regular=PBR.refAttn(q,cond,w,p,heads:2,dimHead:2,scale:s).asArray(Float.self)
            let regional=PBR.refAttn(q,cond,w,p,heads:2,dimHead:2,scale:s,plan:plan).asArray(Float.self)
            // If all source tokens agree, restricting attention to *any*
            // nonempty subset must give the same feature. This catches layout
            // mismatches without sharing any indexing code with the implementation.
            let constant=broadcast(MLXArray([Float(2),-1,4,0.5],[1,1,4]),to:[1,256,4])
            let full=PBR.refAttn(q,constant,w,p,heads:2,dimHead:2,scale:s).asArray(Float.self)
            let subset=PBR.refAttn(q,constant,w,p,heads:2,dimHead:2,scale:s,plan:plan).asArray(Float.self)
            for i in full.indices {XCTAssertEqual(full[i],subset[i],accuracy:1e-5)}
            for i in (n*4)..<regular.count { XCTAssertEqual(regular[i].bitPattern,regional[i].bitPattern) }
            for row in 0..<n {
                for c in 0..<4 {
                    let i=4*row+c
                    if row != 1 && row != n-1 {
                        XCTAssertEqual(regular[i].bitPattern,regional[i].bitPattern)
                    } else {
                        let wa:Float=c<2 ? exp(2*s):1, wb:Float=c<2 ? 3:3*exp(2*s)
                        // Packed values [a0..a3,-a0..-a3] form two wide heads;
                        // the first two lanes per head feed the trained albedo readout.
                        let sign:Float=c<2 ? 1 : -1
                        let local=sign*(a[c%2]*wa+b[c%2]*wb)/(wa+wb)*2+0.4
                        XCTAssertEqual(regional[i],row==1 ? local:0.5*(local+regular[i]),accuracy:1e-5)
                    }
                }
            }
        }
    }
}

extension SurfaceReferencePlanTests {
    func testSeparateReferenceMassFromSpatialInformation() {
        var v=[Float]()
        for i in 0..<256 {let row=i/16, col=i%16;v.append((row+col)%2==0 ? -1 : 1)}
        let source=MLXArray(v,[1,256,1])
        let pooled=PBRWrapper.referenceBankEntry(source,index:1,mode:.native)
        let equal=PBRWrapper.referenceBankEntry(source,index:1,mode:.equalMass)
        let full=PBRWrapper.referenceBankEntry(source,index:1,mode:.full)
        XCTAssertEqual(pooled.shape,[1,64,1]);XCTAssertEqual(equal.shape,full.shape)
        XCTAssertEqual(Set(equal.asArray(Float.self)),[0]);XCTAssertEqual(Set(pooled.asArray(Float.self)),[0])
        XCTAssertEqual(full.asArray(Float.self),v)
        XCTAssertEqual(PBRWrapper.referenceBankEntry(source,index:0,mode:.native).asArray(Float.self),v)
        let small=source[0...,0..<64,0...]
        for mode:PBRWrapper.ReferenceSampling in [.native,.equalMass,.full] {
            XCTAssertEqual(PBRWrapper.referenceBankEntry(small,index:2,mode:mode).asArray(Float.self),Array(v.prefix(64)))
        }
    }
}
