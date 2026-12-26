import Foundation

/// Resolves where model weights live. The app is fully self-contained: ONLY the
/// container layout under Application Support is consulted (DESIGN.md §2.3) —
/// the old hardcoded dev-repo fallbacks are gone. Offline installs go through
/// "Import weights folder…" for legacy models; TRELLIS links verified GGUF files.
///
/// Container layout:
///   <AppSupport>/Modelr/models/{shape-small,shape-large,shape-multiview,paint-trellis,paint-smd}/…
///       exactly the HF repo layouts from ModelCatalog
///   <file>.partial       in-flight downloads (resumable)
///   models/.compat/…     symlink bridges to the vendored pipelines' expected paths
enum ModelStore {
    /// Container-side models root (created on demand).
    static var modelsRoot: URL {
        let base = FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Modelr-Multiview/models", isDirectory: true)
        try? FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        return base
    }

    static func installDir(for model: ModelID) -> URL {
        modelsRoot.appendingPathComponent(model.slug, isDirectory: true)
    }

    private static func fileSize(_ url: URL) -> Int64? {
        (try? FileManager.default.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)[.size] as? Int64) ?? nil
    }

    /// §4.3: installed-state is re-derived from disk at every boot — a fast size
    /// check of every catalog file (hashes were verified when the bytes landed).
    static func isInstalled(_ model: ModelID) -> Bool {
        let dir = installDir(for: model)
        return ModelCatalog.model(model).files.allSatisfy {
            fileSize(dir.appendingPathComponent($0.path)) == $0.bytes
        }
    }

    /// Bytes of catalog files currently present (complete files only).
    static func bytesOnDisk(_ model: ModelID) -> Int64 {
        let dir = installDir(for: model)
        return ModelCatalog.model(model).files.reduce(0) {
            $0 + (fileSize(dir.appendingPathComponent($1.path)) ?? 0)
        }
    }

    /// Everything under models/ (installed weights + partials + compat links).
    static func totalBytesOnDisk() -> Int64 {
        guard let e = FileManager.default.enumerator(
            at: modelsRoot, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey],
            options: [.skipsHiddenFiles]) else { return 0 }
        var total: Int64 = 0
        for case let url as URL in e {
            let v = try? url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
            if v?.isRegularFile == true { total += Int64(v?.fileSize ?? 0) }
        }
        return total
    }

    // MARK: - engine path resolution

    /// The single safetensors checkpoint the in-process `ShapeGenerator` loads.
    /// nil unless the model is fully installed.
    static func shapeWeightsFile(for model: ShapeModel) -> URL? {
        guard isInstalled(model.modelID) else { return nil }
        let relative = model == .multiview ? "hunyuan3d-dit-v2-mv/model.fp16.safetensors" : "model.fp16.safetensors"
        return installDir(for: model.modelID).appendingPathComponent(relative)
    }

    /// Each engine has a verified slot; common GGUFs are shared by links.
    static func paintWeightsRoot(for model: PaintModel) -> URL? {
        isInstalled(model.modelID) ? installDir(for: model.modelID) : nil
    }

    // MARK: - legacy migration (§2.3)

    private static var legacyShapeDir: URL { modelsRoot.appendingPathComponent("shape", isDirectory: true) }
    private static var legacyPaintDir: URL { modelsRoot.appendingPathComponent("paint", isDirectory: true) }

    static var legacyLayoutExists: Bool {
        FileManager.default.fileExists(atPath: legacyShapeDir.path)
    }

    /// Move size-matching legacy files into the new slots, delete the rest, and
    /// remove the legacy roots. Driven by the pure LegacyMigration planner.
    static func performLegacyMigration() {
        let fm = FileManager.default
        var files: [(path: String, bytes: Int64)] = []
        for root in [legacyShapeDir] where fm.fileExists(atPath: root.path) {
            guard let e = fm.enumerator(at: root, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey]) else { continue }
            for case let url as URL in e {
                let v = try? url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
                guard v?.isRegularFile == true else { continue }
                let rel = url.path.replacingOccurrences(of: modelsRoot.path + "/", with: "")
                files.append((rel, Int64(v?.fileSize ?? 0)))
            }
        }
        let plan = LegacyMigration.plan(files: files)
        for move in plan.moves {
            let src = modelsRoot.appendingPathComponent(move.from)
            let dst = installDir(for: move.model).appendingPathComponent(move.to)
            if fileSize(dst) == ModelCatalog.model(move.model).files.first(where: { $0.path == move.to })?.bytes {
                try? fm.removeItem(at: src)                // slot already populated
                continue
            }
            try? fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? fm.removeItem(at: dst)
            try? fm.moveItem(at: src, to: dst)
        }
        for deletion in plan.deletions {
            try? fm.removeItem(at: modelsRoot.appendingPathComponent(deletion))
        }
        try? fm.removeItem(at: legacyShapeDir)
    }
}
