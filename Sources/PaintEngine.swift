import Foundation
import MLX

/// Native texture-only worker, serialized by the existing GPU arbiter.
final class PaintEngine {
    private let queue = DispatchQueue(label: "com.zimeng.Modelr.paint", qos: .userInitiated)

    final class Run: CancellableRun {
        private let lock = NSLock()
        private var _cancelled = false
        var cancelled: Bool { lock.lock(); defer { lock.unlock() }; return _cancelled }
        func cancel() { lock.lock(); _cancelled = true; lock.unlock() }
    }

    func paintTrellis(staged: ProjectStore.StagedPaintRun, weightsRoot: URL,
                      onProgress: @escaping (String, Double?) -> Void,
                      onFinish: @escaping (GenerationOutcome) -> Void) -> Run {
        let run = Run()
        queue.async {
            MLX.GPU.clearCache()
            do {
                try TrellisEngine.execute(staged: staged, root: weightsRoot, run: run, onProgress: onProgress)
                onFinish(run.cancelled ? .failure("Cancelled") : .success)
            } catch {
                onFinish(.failure(run.cancelled ? "Cancelled" : error.localizedDescription))
            }
        }
        return run
    }

    /// Reap/cancel is handled by TrellisEngine. Await the serial queue before
    /// Shape may acquire the GPU. Keep MLX cache handling for shared Shape.
    func evictAndWait() async {
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            queue.async { MLX.GPU.clearCache(); cont.resume() }
        }
    }
}
