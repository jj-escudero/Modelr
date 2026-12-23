// Recover the post-decimation / pre-unwrap input of a Shape GLB control for
// topology and seam audits. Use the same GLB reader and QEM as the real Paint run.
// Does not paint, load model weights, infer vertex matches or write project history.
import Foundation
import Hy3DMLX

let a = CommandLine.arguments
guard a.count == 4, let limit = Int(a[2]), limit > 0 else {
    fatalError("entrada_paint SHAPE.glb MAX_FACES NEW.mesh")
}
let input = URL(fileURLWithPath: a[1]), out = URL(fileURLWithPath: a[3])
let mesh = try GLB.read(input)
let limited = try MeshDecimator.limit(positions: mesh.vertices,
                                      faces: mesh.faces.map { SIMD3($0.0, $0.1, $0.2) },
                                      maximum: limit)
try MeshDecimator.serialize(positions: limited.positions, faces: limited.faces)
    .write(to: out, options: .withoutOverwriting)
print("Input:", mesh.faces.count, "Paint:", limited.positions.count, "vertices;", limited.faces.count, "triangles")
