import Foundation
import ModelrUV

enum UVReceiver {
    /// Every Paint run computes a fresh xatlas atlas from the original Shape.
    /// Atlas seam duplicates retain bit-identical original corner positions
    /// and normals; the remap must reproduce the source triangles in order.
    static func makeReceiver(source: URL, to output: URL) throws {
        let mesh = try MeshExporter.read(meshURL: source, textureURL: nil)
        // Do not accept a mislabeled .tmesh or malformed original as Shape.
        guard (try Data(contentsOf: source)).count == 8 + mesh.vertCount * 24 + mesh.faceCount * 12,
              mesh.verts.allSatisfy(\.isFinite), mesh.normals.allSatisfy(\.isFinite),
              mesh.indices.allSatisfy({ Int($0) < mesh.vertCount }) else {
            throw TrellisContract.failure("The original Shape geometry is invalid.")
        }
        guard let atlas = xatlasUnwrap(vertices: mesh.verts, vertexCount: mesh.vertCount,
                                       faces: mesh.indices, faceCount: mesh.faceCount),
              atlas.vertexCount > 0, atlas.vertexCount == atlas.vmapping.count,
              atlas.uvs.count == atlas.vertexCount * 2,
              atlas.uvs.allSatisfy({ $0.isFinite && (0...1).contains($0) }),
              atlas.indices.count == mesh.indices.count,
              atlas.indices.allSatisfy({ Int($0) < atlas.vmapping.count }),
              atlas.vmapping.allSatisfy({ Int($0) < mesh.vertCount }),
              atlas.indices.map({ atlas.vmapping[Int($0)] }) == mesh.indices else {
            throw TrellisContract.failure("UV unwrap did not preserve all original triangle corners.")
        }
        var data = Data()
        func append<T>(_ values: [T]) { values.withUnsafeBytes { data.append(contentsOf: $0) } }
        append([Int32(atlas.vertexCount), Int32(mesh.faceCount)])
        for raw in [mesh.rawVerts, mesh.rawNormals] {
            for i in atlas.vmapping {
                let offset = Int(i) * 12
                data.append(raw.subdata(in: offset..<offset+12))
            }
        }
        var uv = atlas.uvs
        for i in 0..<atlas.vertexCount { uv[i*2+1] = 1 - uv[i*2+1] }
        append(uv); append(atlas.indices)
        try data.write(to: output, options: .atomic)
    }
}
