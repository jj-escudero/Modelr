import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import HunyuanPaintMLX
import Darwin

/// Texture-only runtime. The native helpers are relocatable app resources,
/// never scripts in a developer workspace. Their inputs and results are private
/// to the staged run; only the unchanged UV receiver and two PNGs are committed.
enum TrellisEngine {
    // At most one GPU job via the arbiter. The quit hook prevents an ordinary
    // app termination from leaving a Metal worker alive in the background.
    private static let childLock = NSLock()
    private static var activeChild: Process?
    private static var quitting = false

    static func stopOnQuit() {
        childLock.lock()
        quitting = true
        let child = activeChild
        childLock.unlock()
        if let child, child.isRunning {
            child.terminate()
            let end = Date().addingTimeInterval(2)
            while child.isRunning && Date() < end { Thread.sleep(forTimeInterval: 0.05) }
            if child.isRunning { kill(child.processIdentifier, SIGKILL) }
            child.waitUntilExit()
        }
    }

    static func execute(staged: ProjectStore.StagedPaintRun, root: URL,
                        run: PaintEngine.Run, onProgress: (String, Double?) -> Void) throws {
        let fm = FileManager.default
        guard let runtime = Bundle.main.resourceURL?.appendingPathComponent("trellis"),
              fm.isExecutableFile(atPath: runtime.appendingPathComponent("texture-field").path),
              fm.isExecutableFile(atPath: runtime.appendingPathComponent("preset-baker").path) else {
            throw TrellisContract.failure("TRELLIS native runtime is missing from this build.")
        }
        let work = fm.temporaryDirectory.appendingPathComponent("modelr-trellis-" + UUID().uuidString)
        try fm.createDirectory(at: work, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: work) }
        func url(_ name: String) -> URL { work.appendingPathComponent(name) }
        func checkCancel() throws { if run.cancelled { throw CancellationError() } }
        try checkCancel()
        onProgress("Rendering fixed mesh / UVs", nil)
        let condition = url("shape.glb"), receiver = url("receiver.glb")
        try MeshExporter.export(meshURL: staged.shapeMesh, texture: nil, format: .glb, to: condition)
        // The GLB exporter needs a PNG to emit UVs. It is not consumed by the
        // native baker; never shipped as a result.
        let placeholder = url("placeholder.png")
        try png(Data([255, 255, 255, 255]), size: 1, baseColor: true, to: placeholder)
        if let existing = staged.receiverMesh {
            // No recomputation of normals, UVs, positions or indices.
            try fm.copyItem(at: existing, to: staged.outMesh)
        } else {
            try makeReceiver(source: staged.shapeMesh, uv: staged.preservedUV, to: staged.outMesh)
        }
        let source = try MeshExporter.read(meshURL: staged.shapeMesh, textureURL: nil)
        let target = try MeshExporter.read(meshURL: staged.outMesh, textureURL: placeholder)
        guard TrellisContract.sameSurface(source, target) else {
            throw TrellisContract.failure("The selected UV receiver does not match the saved Shape. Select the original Shape to create a fresh atlas.")
        }
        try MeshExporter.export(meshURL: staged.outMesh, texture: placeholder, format: .glb, to: receiver)
        try checkCancel()
        let field = url("field.post"), prefix = url("baked")
        var environment = ProcessInfo.processInfo.environment
        // Force our validated mode; ignore developer environment overrides.
        for key in environment.keys where key.hasPrefix("TRELLIS_") || key.hasPrefix("GGML_") || key.hasPrefix("DYLD_") {
            environment.removeValue(forKey: key)
        }
        environment["TRELLIS_STEP2_VISIBILITY"] = "1"
        environment["TRELLIS_DUMP_POST"] = field.path
        let args = ["--model", "trellis", "--texture-mesh", condition.path, "--models", root.path,
                    "--backend", "MTL", "--gpu", "0", "--require-gpu", "--res", "512",
                    "--tex-res", "1024", "--atlas", "2048", "--steps", "12",
                    "--seed", String(UInt32(truncatingIfNeeded: staged.seed)), "--webp", "off",
                    "--normal-map", "off", "--front-axis", "-y", "--blend-temp", "2.0",
                    "--yaw-offset", "0", "--mv-stages", "tex"]
                  + (try TrellisContract.imageArguments(staged.referenceViews))
                  + ["--output", url("must-not-exist.glb").path]
        // The pinned CLI has built-in graph and readback wall-clock profiling.
        // Enable it only in the explicitly requested diagnostic smoke harness.
        let profile = environment["MODELR_UI_SMOKE"] == "1" &&
                      environment["MODELR_STEP4_PROFILE"] == "1"
        try process(runtime.appendingPathComponent("texture-field"), args: args + (profile ? ["--verbose"] : []),
                    environment: environment, log: url("infer.log"), run: run) { line in
            if let (k, n) = TrellisContract.progress(line) {
                onProgress("Painting (\(k)/\(n))", 0.1 + 0.8 * Double(k) / Double(n))
            }
            if line.contains("[tex 4/4]") { onProgress("Decoding PBR field", 0.92) }
        }
        guard fm.fileExists(atPath: field.path), !fm.fileExists(atPath: url("must-not-exist.glb").path) else {
            throw TrellisContract.failure("TRELLIS did not produce the pre-remesh texture field.")
        }
        try checkCancel()
        onProgress("Baking existing UVs", 0.94)
        try process(runtime.appendingPathComponent("preset-baker"),
                    args: [condition.path, receiver.path, field.path, "2048", prefix.path],
                    environment: environment, log: url("bake.log"), run: run) { _ in }
        try checkCancel()
        let audit = try JSONSerialization.jsonObject(with: Data(contentsOf: url("baked-audit.json"))) as? [String: Any]
        guard let covered = audit?["covered"] as? Int, covered > 0,
              let missing = audit?["missing"] as? Int, missing == 0 else {
            throw TrellisContract.failure("TRELLIS could not fully cover the existing UV atlas.")
        }
        for (src, dst) in [(url("baked-base.png"), staged.outTexture), (url("baked-mr.png"), staged.outMR)] {
            guard let source = CGImageSourceCreateWithURL(src as CFURL, nil),
                  let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [String: Any],
                  properties[kCGImagePropertyPixelWidth as String] as? Int == 2048,
                  properties[kCGImagePropertyPixelHeight as String] as? Int == 2048 else {
                throw TrellisContract.failure("Native baker produced an invalid 2048 atlas.")
            }
            try fm.copyItem(at: src, to: dst)
        }
        try checkCancel()
    }

    /// Build a UV receiver once when Shape has no atlas. Atlas seam duplicates
    /// retain the original corner positions and normals; verify the xatlas remap
    /// matches the source indices in order. With an existing UV sidecar, all
    /// source bytes (including indices) are retained verbatim.
    private static func makeReceiver(source: URL, uv: URL?, to output: URL) throws {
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

    /// ImageIO writes non-premultiplied RGBA bytes; glTF interprets baseColor
    /// as sRGB and metallicRoughness as linear G/B. No channel arithmetic.
    private static func png(_ rgba: Data, size: Int, baseColor: Bool, to output: URL) throws {
        guard rgba.count == size * size * 4,
              let provider = CGDataProvider(data: rgba as CFData),
              let image = CGImage(width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32,
                                  bytesPerRow: size*4, space: baseColor ? CGColorSpace(name: CGColorSpace.sRGB)! : CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let dest = CGImageDestinationCreateWithURL(output as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw TrellisContract.failure("Invalid TRELLIS RGBA atlas.")
        }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { throw TrellisContract.failure("Could not save TRELLIS atlas.") }
    }

    /// Drain progress from an ordinary file (no pipe backpressure). Native sampler
    /// flushes its carriage-return progress bars at every completed step. Kill
    /// and reap the child before releasing the arbiter or deleting scratch.
    private static func process(_ executable: URL, args: [String], environment: [String: String],
                                log: URL, run: PaintEngine.Run, line: (String) -> Void) throws {
        if run.cancelled { throw CancellationError() }
        try Data().write(to: log)
        let writer = try FileHandle(forWritingTo: log)
        let reader = try FileHandle(forReadingFrom: log)
        defer { try? writer.close(); try? reader.close() }
        let child = Process()
        child.executableURL = executable; child.arguments = args
        child.environment = environment
        child.standardOutput = writer; child.standardError = writer
        childLock.lock()
        do {
            if quitting { throw CancellationError() }
            try child.run()
            activeChild = child
            childLock.unlock()
        } catch {
            childLock.unlock()
            throw error
        }
        defer {
            childLock.lock()
            if activeChild === child { activeChild = nil }
            childLock.unlock()
        }
        var pending = "", tail = ""
        func drain() {
            guard let bytes = try? reader.readToEnd(), !bytes.isEmpty else { return }
            pending += String(decoding: bytes, as: UTF8.self)
            let lines = pending.components(separatedBy: CharacterSet.newlines)
            pending = lines.last ?? ""
            for record in lines.dropLast() { line(record); tail += record + "\n" }
            tail = String(tail.suffix(3000))
        }
        defer {
            if ProcessInfo.processInfo.environment["MODELR_UI_SMOKE"] == "1",
               let path = ProcessInfo.processInfo.environment["MODELR_SMOKE_OUT"] {
                try? FileManager.default.copyItem(at: log, to: URL(fileURLWithPath: path).appendingPathComponent(log.lastPathComponent))
            }
        }
        while child.isRunning {
            if run.cancelled {
                child.terminate()
                let end = Date().addingTimeInterval(2)
                while child.isRunning && Date() < end { Thread.sleep(forTimeInterval: 0.05) }
                if child.isRunning { kill(child.processIdentifier, SIGKILL) }
                child.waitUntilExit()
                throw CancellationError()
            }
            drain()
            Thread.sleep(forTimeInterval: 0.25)
        }
        child.waitUntilExit(); drain()
        if run.cancelled { throw CancellationError() }
        guard child.terminationStatus == 0 else { throw TrellisContract.failure("Native TRELLIS failed (\(child.terminationStatus)): \(tail)") }
    }
}
