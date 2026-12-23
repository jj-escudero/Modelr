import Foundation
import MLX

/// Snapshot of the post-repair material on the exact export topology. Map values
/// are normalized RGB floats, row-major from the top left, before PNG quantization.
/// Value-semantic buffers prevent reviewer-side edits to geometry or MR.
public struct PBRMaterialSnapshot {
    public let vertices: [Float], faces: [UInt32], uvs: [Float], normals: [Float]
    public let size: Int, albedo: [Float], metallicRoughness: [Float]
}

/// Synchronous experimental extension point, not an acceptance policy. Return nil
/// to keep the exact parent; only a full replacement albedo is permitted.
public typealias PBRAlbedoReviewer = (PBRMaterialSnapshot, () -> Bool) throws -> [Float]?

enum PBRMaterialReview {
    /// A nil result here means cancellation, not reviewer abstention.
    static func apply(_ reviewer: PBRAlbedoReviewer?, vertices: [Float], faces: [UInt32],
                      uvs: [Float], normals: [Float], size: Int, albedo: MLXArray,
                      mr: MLXArray, cancelled: () -> Bool) throws -> MLXArray? {
        guard !cancelled() else { return nil }
        guard let reviewer else { return albedo } // production: no copies, no GPU readback
        func invalid(_ reason: String) -> NSError {
            NSError(domain:"PBRMaterialReview",code:1,userInfo:[NSLocalizedDescriptionKey:reason])
        }
        let count = vertices.count / 3
        guard count > 0, vertices.count == count*3, normals.count == vertices.count,
              uvs.count == count*2, !faces.isEmpty, faces.count % 3 == 0,
              faces.allSatisfy({ Int($0) < count }), vertices.allSatisfy(\.isFinite),
              normals.allSatisfy(\.isFinite), uvs.allSatisfy({ (0...1).contains($0) }),
              size > 0, albedo.shape == [size,size,3], mr.shape == albedo.shape
        else { throw invalid("Invalid parent geometry or material dimensions") }
        func valid(_ values: [Float]) -> Bool { values.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= 1 } }
        let a = albedo.asType(.float32).asArray(Float.self)
        guard !cancelled() else { return nil }
        let m = mr.asType(.float32).asArray(Float.self)
        guard valid(a), valid(m) else { throw invalid("Invalid parent material values") }
        guard !cancelled() else { return nil }
        let material = PBRMaterialSnapshot(vertices:vertices,faces:faces,uvs:uvs,normals:normals,
                                           size:size,albedo:a,metallicRoughness:m)
        let edited = try reviewer(material,cancelled)
        guard !cancelled() else { return nil }
        guard let edited else { return albedo }
        guard edited.count == a.count, valid(edited) else { throw invalid("Invalid reviewed albedo") }
        guard !cancelled() else { return nil }
        return MLXArray(edited,[size,size,3])
    }
}
