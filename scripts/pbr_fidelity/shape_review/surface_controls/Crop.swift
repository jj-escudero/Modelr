import Foundation
import MLX
@testable import HunyuanPaintMLX

struct Plan:Decodable {
    let camaras:[[Float]], centro:[Float]?, ancho:Float?
    func valid() -> Bool {
        guard camaras.count==6,camaras.allSatisfy({$0.count==2 && $0.allSatisfy(\.isFinite) && abs($0[0])<=90}) else {return false}
        switch (centro,ancho) {
        case (nil,nil):return true
        case let (.some(c),.some(w)):return c.count==3 && c.allSatisfy(\.isFinite) && w.isFinite && w>0 && (1.2/w).isFinite
        default:return false
        }
    }
}

/// Keep clip Z/W exactly. Camera center is a world location in the renderer's
/// global normalized frame, *not* an input-mesh or per-crop coordinate.
func cropClip(_ clip: MLXArray, around centerClip: MLXArray, factor: Float) -> MLXArray {
    let centerNDC=centerClip[0...,0..<2]/centerClip[0...,3..<4]
    let xy=(clip[0...,0..<2] - clip[0...,3..<4]*centerNDC)*factor
    return concatenated([xy,clip[0...,2..<4]],axis:1)
}

/// Same normalized global attributes as MeshRender.renderControl. Interpolate
/// at the zoomed fragment, without changing its world normal or world position.
func cropControls(_ render:MeshRender, _ fi:MLXArray, _ ba:MLXArray, _ tri:MLXArray) -> (MLXArray,MLXArray) {
    let mask=(fi .> 0).asType(.float32).expandedDimensions(axis:2)
    let n=SwiftRaster.interpolate(render.worldVN,fi,ba,tri)
    let pos=SwiftRaster.interpolate((0.5-render.vtxPos/render.scaleFactor).asType(.float32),fi,ba,tri)
    return (clip(((n*mask+(1-mask))+1)*0.5,min:0,max:1),clip(pos*mask+(1-mask),min:0,max:1))
}
