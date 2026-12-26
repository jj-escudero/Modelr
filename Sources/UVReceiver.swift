import Foundation
import ModelrUV

enum UVReceiver {
    /// Build a UV receiver once when Shape has no atlas. Atlas seam duplicates
    /// retain the original corner positions and normals; verify the xatlas remap
    /// matches the source indices in order. With an existing UV sidecar, all
    /// source bytes (including indices) are retained verbatim.
    static func makeReceiver(source: URL, uv: URL?, to output: URL) throws {
        let mesh = try MeshExporter.read(meshURL: source, textureURL: nil)
        var data = Data()
        func append<T>(_ values: [T]) { values.withUnsafeBytes { data.append(contentsOf: $0) } }
        if let uv {
            let bytes = try Data(contentsOf: uv)
            guard bytes.count == mesh.vertCount * 8 else { throw TrellisContract.failure("Original UV array is invalid.") }
            append([Int32(mesh.vertCount), Int32(mesh.faceCount)])
            data.append(mesh.rawVerts); data.append(mesh.rawNormals); data.append(bytes); data.append(mesh.rawFaces)
        } else {
            guard let atlas = xatlasUnwrap(vertices: mesh.verts, vertexCount: mesh.vertCount,
                                           faces: mesh.indices, faceCount: mesh.faceCount),
                  atlas.indices.count == mesh.indices.count,
                  atlas.indices.allSatisfy({ Int($0) < atlas.vmapping.count }),
                  atlas.vmapping.allSatisfy({ Int($0) < mesh.vertCount }),
                  atlas.indices.map({ atlas.vmapping[Int($0)] }) == mesh.indices else {
                throw TrellisContract.failure("UV unwrap did not preserve all original triangle corners.")
            }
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
        }
        try data.write(to: output, options: .atomic)
    }

}
