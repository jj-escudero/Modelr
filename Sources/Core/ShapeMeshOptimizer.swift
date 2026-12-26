import Foundation
import CShapeGeometry

/// Geometry-only finalization of *new* Shape generations. The existing limit
/// remains the hard cap. STEP 6 is a second, conservative optimization of
/// that capped mesh, guided by the original dense surface, before any UVs.
enum ShapeMeshOptimizer {
    struct Result {
        let positions: [SIMD3<Float>]
        let faces: [SIMD3<UInt32>]
        let intermediateFaces: Int
        let stats: ModelrGeometryStats?
        let usedFallback: Bool

        var changed: Bool {
            intermediateFaces != faces.count || (stats?.flips ?? 0) > 0
        }
    }

    private final class CancelBox {
        let cancelled: () -> Bool
        init(_ cancelled: @escaping () -> Bool) { self.cancelled = cancelled }
    }

    private static let poll: @convention(c) (UnsafeMutableRawPointer?) -> Int32 = { context in
        guard let context else { return 0 }
        return Unmanaged<CancelBox>.fromOpaque(context).takeUnretainedValue().cancelled() ? 1 : 0
    }

    /// The common pipeline used by ShapeEngine and regression tests. No paths,
    /// saved-project mutation, GPU operations or paint work.
    static func prepare(positions: [SIMD3<Float>], faces: [SIMD3<UInt32>],
                        maximum: Int?, isCancelled: @escaping () -> Bool = { false },
                        progress: (String) -> Void = { _ in }) throws -> Result {
        if isCancelled() { throw CancellationError() }
        // Reject malformed geometry before the original simplifier indexes it.
        guard valid(positions, faces) else { throw invalidMesh() }
        let base: MeshDecimator.ParsedMesh
        if let maximum, faces.count > maximum {
            progress("Building mesh · limiting triangles")
            let limited = try MeshDecimator.limit(positions: positions, faces: faces, maximum: maximum)
            base = .init(positions: limited.positions, faces: limited.faces)
        } else {
            base = .init(positions: positions, faces: faces)
        }
        if isCancelled() { throw CancellationError() }
        progress("Building mesh · optimizing geometry")
        let result = try optimize(positions: base.positions, faces: base.faces,
                                  densePositions: positions, denseFaces: faces,
                                  isCancelled: isCancelled)
        if let maximum, result.faces.count > maximum {
            // Normally impossible: the native stage never adds triangles.
            throw invalidMesh()
        }
        return result
    }

    /// Same native stage on an already capped mesh; used by the STEP 6
    /// regression runner as well as by prepare. On a safety rejection keep the
    /// proven hard-capped input, not a partially invalid mesh.
    static func optimize(positions: [SIMD3<Float>], faces: [SIMD3<UInt32>],
                         densePositions: [SIMD3<Float>], denseFaces: [SIMD3<UInt32>],
                         isCancelled: @escaping () -> Bool = { false }) throws -> Result {
        if isCancelled() { throw CancellationError() }
        guard valid(positions, faces), valid(densePositions, denseFaces) else { throw invalidMesh() }

        func packed<T>(_ triples: [SIMD3<T>]) -> [T] where T: SIMDScalar {
            var result: [T] = []
            result.reserveCapacity(triples.count * 3)
            for x in triples { result.append(x.x); result.append(x.y); result.append(x.z) }
            return result
        }
        let p = packed(positions), f = packed(faces)
        let dp = packed(densePositions), df = packed(denseFaces)
        if isCancelled() { throw CancellationError() }
        var resultP = [Float](repeating: 0, count: p.count)
        var resultF = [UInt32](repeating: 0, count: f.count)
        var stats = ModelrGeometryStats()
        let box = CancelBox(isCancelled)
        let context = Unmanaged.passUnretained(box).toOpaque()
        let status = withExtendedLifetime(box) {
            modelr_optimize_shape(p, UInt32(positions.count), f, UInt32(faces.count),
                                  dp, UInt32(densePositions.count), df, UInt32(denseFaces.count),
                                  &resultP, &resultF, &stats, poll, context)
        }
        if status == 1 || isCancelled() { throw CancellationError() }
        if status == 2 { throw invalidMesh() }

        func fallback() -> Result {
            .init(positions: positions, faces: faces, intermediateFaces: faces.count,
                  stats: nil, usedFallback: true)
        }
        guard status == 0, stats.output_vertices >= 3, stats.output_faces > 0,
              Int(stats.output_vertices) <= positions.count, Int(stats.output_faces) <= faces.count else {
            return fallback()
        }
        let outP = (0..<Int(stats.output_vertices)).map {
            SIMD3(resultP[$0*3], resultP[$0*3+1], resultP[$0*3+2])
        }
        let outF = (0..<Int(stats.output_faces)).map {
            SIMD3(resultF[$0*3], resultF[$0*3+1], resultF[$0*3+2])
        }
        guard valid(outP, outF) else { return fallback() }
        return .init(positions: outP, faces: outF, intermediateFaces: faces.count,
                     stats: stats, usedFallback: false)
    }

    private static func valid(_ p: [SIMD3<Float>], _ f: [SIMD3<UInt32>]) -> Bool {
        p.count >= 3 && !f.isEmpty && p.count <= Int(Int32.max) && f.count <= Int(Int32.max) &&
        p.allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite } &&
        f.allSatisfy { Int(max($0.x, max($0.y, $0.z))) < p.count }
    }

    private static func invalidMesh() -> NSError {
        NSError(domain: "ShapeMeshOptimizer", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "The generated geometry is invalid."])
    }
}
