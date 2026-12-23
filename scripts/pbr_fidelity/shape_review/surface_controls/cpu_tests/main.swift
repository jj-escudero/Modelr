import Foundation
import MLX
@testable import HunyuanPaintMLX

func close(_ a:Float,_ b:Float,_ eps:Float=2e-6) { precondition(abs(a-b)<=eps,"\(a) vs \(b)") }
let angles=[[Float]](repeating:[28,57],count:6)
precondition(Plan(camaras:angles,centro:nil,ancho:nil).valid())
precondition(Plan(camaras:angles,centro:[0,0,0],ancho:0.2).valid())
for p in [Plan(camaras:angles,centro:nil,ancho:1),Plan(camaras:angles,centro:[0,0],ancho:1),
          Plan(camaras:angles,centro:[.nan,0,0],ancho:1),Plan(camaras:angles,centro:[0,0,0],ancho:0)] {
    precondition(!p.valid())
}
Device.withDefaultDevice(.cpu) {
    let r=MeshRender()
    r.loadMesh([-1,-1,0, 1,-1,1, 0,1,0],[0,1,2])
    let at:[Float]=[0.11,0.07,-0.18], center=MLXArray(at,[1,3])
    let basis=MLXArray([Float(0),0,0,1,0,0,0,1,0,0,0,1],[4,3])
    let v=r.vtxPos.asArray(Float.self), factor:Float=1.2/0.4
    for (e,a):(Float,Float) in [(0,0),(31,47),(-41,201),(90,0)] {
        let c=r.project(center,e,a).clip
        let orig=r.project(r.vtxPos,e,a).clip
        let old=orig.asArray(Float.self)
        let zero=cropClip(c,around:c,factor:factor).asArray(Float.self)
        close(zero[0],0);close(zero[1],0)
        let cropped=cropClip(orig,around:c,factor:factor).asArray(Float.self)
        let b=cropClip(r.project(basis,e,a).clip,around:c,factor:factor).asArray(Float.self)
        for i in 0..<3 {
            for axis in 0..<4 {
                var value=b[axis]
                for k in 0..<3 {value += v[i*3+k]*(b[(k+1)*4+axis]-b[axis])}
                close(value,cropped[i*4+axis])
                if axis>=2 {precondition(old[i*4+axis].bitPattern==cropped[i*4+axis].bitPattern)}
                else {
                    let cc=c.asArray(Float.self)
                    close(cropped[i*4+axis]/cropped[i*4+3],factor*(old[i*4+axis]/old[i*4+3]-cc[axis]/cc[3]))
                }
            }
        }
        let world0=MLXArray([Float(0),0,0],[1,3])
        let identity=cropClip(orig,around:r.project(world0,e,a).clip,factor:1).asArray(Float.self)
        for i in old.indices {close(old[i],identity[i])}
    }
    let trials:[Float]=[0.125,0.25,0.625],tri=MLXArray([Int32(0),1,2],[1,3])
    let (n,p)=cropControls(r,MLXArray([Int32(1),0],[1,2]),MLXArray(trials+[0,0,0],[1,2,3]),tri)
    let normals=r.worldVN.asArray(Float.self), observed=n.asArray(Float.self),position=p.asArray(Float.self)
    for k in 0..<3 {
        var wn:Float=0,wp:Float=0
        for i in 0..<3 {wn += trials[i]*normals[i*3+k];wp += trials[i]*v[i*3+k]}
        close(observed[k],(wn+1)/2);close(position[k],0.5-wp/r.scaleFactor)
        close(observed[3+k],1);close(position[3+k],1)
    }
}
print("PASS: schema, four camera transforms, basis reconstruction, depth/W identity, global fragment attributes and white background (CPU).")
