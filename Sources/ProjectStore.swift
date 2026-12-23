import Foundation
import Observation
import AppKit

/// The file + persistence service: owns projects, their on-disk folders, image
/// processing, and the stage/commit lifecycle of generation files. All LIVE job
/// state (running/failed/progress, tokens, downloads) lives in AppState and is
/// driven by AppRuntime through the reducer — this store performs no engine or
/// network work.
@MainActor
@Observable
final class ProjectStore {
    private(set) var projects: [Project] = []
    var selection: Project.ID?

    /// Bumped whenever input.png is rewritten, so the preview reloads from disk.
    private var inputVersions: [Project.ID: Int] = [:]
    /// Transient import/processing error per project (image pipeline only).
    private(set) var importErrors: [Project.ID: String] = [:]

    func clearImportError(_ id: Project.ID) { importErrors[id] = nil }

    private let rootDir: URL

    /// `rootDir` defaults to Application Support; tests inject a temp directory for
    /// isolation (nothing else varies by root).
    init(rootDir: URL? = nil) {
        self.rootDir = rootDir ?? FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Modelr-Multiview", isDirectory: true)
        try? FileManager.default.createDirectory(at: projectsDir, withIntermediateDirectories: true)
        load()
    }

    // MARK: - paths

    private var indexFile: URL { rootDir.appendingPathComponent("projects.json") }
    private var projectsDir: URL { rootDir.appendingPathComponent("projects", isDirectory: true) }
    private func folder(for id: Project.ID) -> URL {
        projectsDir.appendingPathComponent(id.uuidString, isDirectory: true)
    }

    func imageURL(for project: Project) -> URL? {
        guard let name = project.inputImageName else { return nil }
        let url = folder(for: project.id).appendingPathComponent(name)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    func inputVersion(_ id: Project.ID) -> Int { inputVersions[id] ?? 0 }

    func multiviewURL(_ view: String, for project: Project) -> URL? {
        guard let name = project.multiViewImagesRaw?[view] else { return nil }
        let url = folder(for: project.id).appendingPathComponent(name)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    private static let requiredSideViews = ["left", "back", "right"]
    private static let paintOnlyViews = ["top", "bottom"]
    private static var allExtraViews: [String] { requiredSideViews + paintOnlyViews }

    private static let requiredPaintViews = ["front"] + requiredSideViews
    static let paintViewKeys = requiredPaintViews + paintOnlyViews

    /// Automatic Paint can only use its immutable generation snapshot. For a manual
    /// repaint, preserve Shape's conditioning views; snapshot all other live inputs.
    private func paintSources(_ project: Project, shape: Generation, automatic: Bool)
        -> (urls: [String: URL], live: Set<String>) {
        var urls: [String: URL] = [:]
        var live = Set<String>()
        for key in Self.paintViewKeys {
            let fromShape = !shape.isImported && (automatic || key == "front" ||
                (shape.shapeModel == .multiview && Self.requiredSideViews.contains(key)))
            if fromShape {
                let name = key == "front" ? shape.inputFileName : shape.multiViewImagesRaw?[key]
                if let name {
                    let url = folder(for: project.id).appendingPathComponent(name)
                    if FileManager.default.isReadableFile(atPath: url.path) { urls[key] = url }
                }
            }
            if !automatic && urls[key] == nil {
                if let url = (key == "front" ? imageURL(for: project) : multiviewURL(key, for: project)) {
                    urls[key] = url
                    live.insert(key)
                }
            }
        }
        return (urls, live)
    }

    func missingPaintViews(for project: Project, newShape: Bool = false) -> [String] {
        if !newShape, let current = project.currentGeneration {
            let shape = current.kind == .shape ? current : project.generations.first { $0.id == current.sourceShapeID }
            if let shape {
                let sources = paintSources(project, shape: shape, automatic: false)
                return Self.requiredPaintViews.filter { sources.urls[$0] == nil }
            }
        }
        return Self.requiredPaintViews.filter { ($0 == "front" ? imageURL(for: project) : multiviewURL($0, for: project)) == nil }
    }

    func setMultiviewImage(_ image: NSImage, view: String, for id: Project.ID) {
        guard Self.allExtraViews.contains(view),
              let i = projects.firstIndex(where: { $0.id == id }), let data = image.pngData() else { return }
        do {
            let dir = folder(for: id)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let name = "view_\(view).png"
            try data.write(to: dir.appendingPathComponent(name), options: .atomic)
            var views = projects[i].multiViewImagesRaw ?? [:]; views[view] = name
            projects[i].multiViewImagesRaw = views
            inputVersions[id, default: 0] += 1
            save()
        } catch { importErrors[id] = "Couldn't import \(view) view: \(error.localizedDescription)" }
    }
    func setMultiviewImage(fromURL url: URL, view: String, for id: Project.ID) {
        guard let image = NSImage(contentsOf: url) else { importErrors[id] = "Couldn't read image."; return }
        setMultiviewImage(image, view: view, for: id)
    }

    /// Remove only the working image; immutable history snapshots remain intact.
    func clearMultiviewImage(_ view: String, for id: Project.ID) {
        guard Self.allExtraViews.contains(view),
              let i = projects.firstIndex(where: { $0.id == id }) else { return }
        let url = folder(for: id).appendingPathComponent("view_\(view).png")
        try? FileManager.default.removeItem(at: url)
        projects[i].multiViewImagesRaw?.removeValue(forKey: view)
        inputVersions[id, default: 0] += 1
        save()
    }

    private func clearInputFiles(in folderURL: URL) {
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(atPath: folderURL.path) else { return }
        for item in items where item.hasPrefix("input.") || item.hasPrefix("source.") || item.hasPrefix("mask.") {
            try? fm.removeItem(at: folderURL.appendingPathComponent(item))
        }
    }

    /// Delete streamed preview meshes for a project (runtime calls this when a
    /// shape run ends, cancels, or fails).
    func clearStreamFiles(for id: Project.ID) {
        let fm = FileManager.default
        let dir = folder(for: id)
        guard let items = try? fm.contentsOfDirectory(atPath: dir.path) else { return }
        for item in items where (item.hasPrefix("preview_") && item.hasSuffix(".mesh"))
            || (item.hasPrefix("points_") && item.hasSuffix(".bin")) {
            try? fm.removeItem(at: dir.appendingPathComponent(item))
        }
    }

    /// Delete streamed paint view grids for a project.
    func clearPaintStreamFiles(for id: Project.ID) {
        let fm = FileManager.default
        let dir = folder(for: id)
        guard let items = try? fm.contentsOfDirectory(atPath: dir.path) else { return }
        for item in items where item.hasPrefix("paint_views_") && item.hasSuffix(".png") {
            try? fm.removeItem(at: dir.appendingPathComponent(item))
        }
    }

    func meshURL(for project: Project) -> URL? {
        if let gen = project.currentGeneration {
            let url = folder(for: project.id).appendingPathComponent(gen.meshFileName)
            return FileManager.default.fileExists(atPath: url.path) ? url : nil
        }
        // legacy fallback (pre-migration)
        guard let name = project.outputMeshName else { return nil }
        let url = folder(for: project.id).appendingPathComponent(name)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// The input-image snapshot for a saved generation (for history thumbnails).
    func inputURL(for generation: Generation, in id: Project.ID) -> URL? {
        guard !generation.inputFileName.isEmpty else { return nil }
        let url = folder(for: id).appendingPathComponent(generation.inputFileName)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// The untextured shape geometry for the current selection — for a paint
    /// version, the shape it was textured from. Always the "model".
    func shapeMeshURL(for project: Project) -> URL? {
        guard let gen = project.currentGeneration else { return nil }
        let shapeName: String
        if gen.kind == .shape {
            shapeName = gen.meshFileName
        } else if let sid = gen.sourceShapeID,
                  let s = project.generations.first(where: { $0.id == sid }) {
            shapeName = s.meshFileName
        } else {
            return nil
        }
        let url = folder(for: project.id).appendingPathComponent(shapeName)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// Viewer content for the selected version: textured for a paint version, the
    /// plain shape mesh otherwise.
    func currentViewerContent(for project: Project) -> ViewerContent? {
        guard let gen = project.currentGeneration else { return nil }
        let dir = folder(for: project.id)
        let mesh = dir.appendingPathComponent(gen.meshFileName)
        guard FileManager.default.fileExists(atPath: mesh.path) else { return nil }
        if gen.kind == .paint, let texName = gen.paintedTextureFileName {
            let tex = dir.appendingPathComponent(texName)
            if FileManager.default.fileExists(atPath: tex.path) {
                // PBR version: hand the viewer the albedo + metallic-roughness pair
                // for physically-based lighting; Color versions stay flat-textured.
                if let mrName = gen.paintedMRFileName {
                    let mr = dir.appendingPathComponent(mrName)
                    if FileManager.default.fileExists(atPath: mr.path) {
                        return .pbrMesh(mesh, albedo: tex, metallicRoughness: mr)
                    }
                }
                return .texturedMesh(mesh, tex)
            }
        }
        return .mesh(mesh)
    }

    func selectGeneration(_ genID: UUID, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].selectedGenerationID = genID
        save()
    }

    func deleteGeneration(_ genID: UUID, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }),
              projects[i].generations.contains(where: { $0.id == genID }) else { return }
        let dir = folder(for: id)
        // Cascade: deleting a shape also removes the paint versions that textured it,
        // so no paint version is left pointing at a missing source.
        let toRemove = projects[i].generations.filter { $0.id == genID || $0.sourceShapeID == genID }
        let removedIDs = Set(toRemove.map { $0.id })
        func fileNames(_ gen: Generation) -> [String] {
            [gen.meshFileName, gen.inputFileName, gen.sourceFileName, gen.maskFileName, gen.denseMeshFileName, gen.importedOriginalFileName, gen.importedUVFileName,
             gen.paintedMeshFileName, gen.paintedTextureFileName, gen.paintedMRFileName]
                .compactMap { $0 }.filter { !$0.isEmpty } + Array((gen.multiViewImagesRaw ?? [:]).values)
        }
        // Paint versions share their input/source/mask snapshots with the shape they
        // textured — never delete a file a surviving generation still references.
        let stillReferenced = Set(projects[i].generations
            .filter { !removedIDs.contains($0.id) }
            .flatMap(fileNames))
        for gen in toRemove {
            for name in fileNames(gen) where !stillReferenced.contains(name) {
                try? FileManager.default.removeItem(at: dir.appendingPathComponent(name))
            }
        }
        let removed = removedIDs
        projects[i].generations.removeAll { removed.contains($0.id) }
        if let sel = projects[i].selectedGenerationID, removed.contains(sel) {
            projects[i].selectedGenerationID = projects[i].generations.last?.id
        }
        save()
    }

    /// Load a saved version's image (source + mask + cutout) back into the project's
    /// working files, so it can be edited and regenerated into a new version.
    func restoreGeneration(_ genID: UUID, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }),
              let gen = projects[i].generations.first(where: { $0.id == genID }) else { return }
        let dir = folder(for: id)
        let fm = FileManager.default
        clearInputFiles(in: dir)   // clears working input/source/mask, not the gen_* snapshots

        if let srcName = gen.sourceFileName, fm.fileExists(atPath: dir.appendingPathComponent(srcName).path) {
            let ext = (srcName as NSString).pathExtension.isEmpty ? "png" : (srcName as NSString).pathExtension
            let dest = dir.appendingPathComponent("source.\(ext)")
            try? fm.copyItem(at: dir.appendingPathComponent(srcName), to: dest)
            projects[i].sourceImageName = dest.lastPathComponent
        } else {
            projects[i].sourceImageName = nil   // old version without a source snapshot
        }
        if let maskName = gen.maskFileName, fm.fileExists(atPath: dir.appendingPathComponent(maskName).path) {
            try? fm.copyItem(at: dir.appendingPathComponent(maskName), to: dir.appendingPathComponent("mask.png"))
            projects[i].removeBackground = true
        } else {
            projects[i].removeBackground = false
        }
        let inputSnap = dir.appendingPathComponent(gen.inputFileName)
        if fm.fileExists(atPath: inputSnap.path) {
            try? fm.copyItem(at: inputSnap, to: dir.appendingPathComponent("input.png"))
            projects[i].inputImageName = "input.png"
        } else {
            projects[i].inputImageName = nil   // snapshot missing → no working input
        }
        if gen.shapeModel == .multiview || gen.multiViewImagesRaw != nil {
            let views = gen.multiViewImagesRaw ?? [:]
            for view in Self.allExtraViews {
                try? fm.removeItem(at: dir.appendingPathComponent("view_\(view).png"))
            }
            var restored: [String: String] = [:]
            for (view, name) in views where Self.allExtraViews.contains(view) {
                let dest = dir.appendingPathComponent("view_\(view).png")
                try? fm.removeItem(at: dest)
                if (try? fm.copyItem(at: dir.appendingPathComponent(name), to: dest)) != nil { restored[view] = dest.lastPathComponent }
            }
            projects[i].multiViewImagesRaw = restored
        }
        inputVersions[id, default: 0] += 1
        save()
    }

    func project(_ id: Project.ID) -> Project? { projects.first { $0.id == id } }

    // MARK: - CRUD

    @discardableResult
    func newProject() -> Project {
        let project = Project(name: nextUntitledName())
        try? FileManager.default.createDirectory(at: folder(for: project.id), withIntermediateDirectories: true)
        projects.insert(project, at: 0)
        selection = project.id
        save()
        return project
    }

    /// Create a texture-only project from a validated, static source. The imported
    /// mesh and its optional UV sidecar are immutable base generation snapshots.
    @discardableResult
    func importMesh(from url: URL, geometry: MeshImport.Geometry) throws -> Project {
        var project = Project(name: url.deletingPathExtension().lastPathComponent)
        project.importedMeshNameRaw = url.lastPathComponent
        project.shapeModel = .multiview // reference grid, not a shape-engine job
        project.preserveImportedUV = geometry.uvs != nil
        let id = UUID(), dir = folder(for: project.id)
        let stem = "gen_\(id.uuidString)"
        let file = dir.appendingPathComponent(stem + ".mesh")
        let original = dir.appendingPathComponent(stem + "_original." + url.pathExtension.lowercased())
        let uv = dir.appendingPathComponent(stem + "_uv.bin")
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try FileManager.default.copyItem(at: url, to: original)
            try MeshDecimator.serialize(positions: geometry.positions, faces: geometry.faces).write(to: file)
            if let data = geometry.uvData { try data.write(to: uv) }
        } catch {
            try? FileManager.default.removeItem(at: dir)
            throw error
        }
        var generation = Generation(id: id, createdAt: Date(), modelRaw: ShapeModel.multiview.rawValue,
                                    quantRaw: Quantization.full.rawValue, steps: 0, removeBackground: false,
                                    meshFileName: file.lastPathComponent, inputFileName: "", durationSeconds: nil)
        generation.importedOriginalFileName = original.lastPathComponent
        generation.importedUVFileName = geometry.uvs != nil ? uv.lastPathComponent : nil
        generation.originalTriangleCountRaw = geometry.faces.count
        generation.triangleCountRaw = geometry.faces.count
        project.generations = [generation]
        project.selectedGenerationID = id
        projects.insert(project, at: 0); selection = project.id; save()
        return project
    }

    func setPreserveImportedUV(_ on: Bool, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].preserveImportedUV = on
        save()
    }

    /// Remove the project and its folder. The runtime cancels any live jobs
    /// before calling this.
    func delete(_ id: Project.ID) {
        try? FileManager.default.removeItem(at: folder(for: id))
        projects.removeAll { $0.id == id }
        importErrors[id] = nil
        if selection == id { selection = projects.first?.id }
        save()
    }

    func rename(_ id: Project.ID, to name: String) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        projects[i].name = trimmed
        save()
    }

    func setShapeModel(_ model: ShapeModel, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].shapeModel = model
        save()
    }

    func setTriangleLimit(_ limit: Int?, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].triangleLimit = limit
        save()
    }

    func setAutoPaint(_ enabled: Bool, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].autoPaint = enabled
        save()
    }

    func setPaintProjection(_ on: Bool, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].paintProjectReferences = on
        save()
    }

    func setDiffusionReferences(_ enabled:Bool, for id:Project.ID) {
        guard let i=projects.firstIndex(where:{ $0.id == id }) else { return }
        projects[i].paintDiffusionReferencesRaw=enabled
        save()
    }

    func setOcclusionRepair(_ enabled:Bool, for id:Project.ID) {
        guard let i=projects.firstIndex(where:{ $0.id == id }) else { return }
        projects[i].paintRepairOcclusionsRaw=enabled
        save()
    }

    func setPaintDenseBake(_ on: Bool, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].paintDenseBake = on
        save()
    }

    func setPaintModel(_ model: PaintModel, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].paintModel = model
        save()
    }

    func setQuantization(_ quant: Quantization, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].quantization = quant
        save()
    }

    func setAdvancedMode(_ on: Bool, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        // Entering advanced: seed the fields from the current normal preset so the
        // configuration carries over instead of jumping to unrelated defaults.
        if on && !projects[i].advancedMode {
            let s = projects[i].resolvedSettings   // normal preset (advancedMode still false)
            projects[i].shapeModel = s.model
            projects[i].quantization = s.quant
            projects[i].steps = s.steps
            projects[i].guidance = s.guidance
            projects[i].octree = s.octree
        }
        projects[i].advancedMode = on
        save()
    }
    func setQuality(_ q: QualityPreset, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].quality = q
        save()
    }
    func setSteps(_ n: Int, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].steps = n
        save()
    }
    func setGuidance(_ g: Double, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].guidance = g
        save()
    }
    func setOctree(_ o: Int, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].octree = o
        save()
    }
    func setSeed(_ s: UInt64?, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].seed = s
        save()
    }

    func setPaintAdvanced(_ on: Bool, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        if on && !projects[i].paintAdvanced {
            let s = projects[i].resolvedPaintSettings   // seed from the normal preset
            projects[i].paintRes = s.res; projects[i].paintSteps = s.steps
            projects[i].paintTex = s.tex; projects[i].paintSuperres = s.superres
            projects[i].paintFaces = s.faces
        }
        projects[i].paintAdvanced = on
        save()
    }
    func setPaintQuality(_ q: PaintQuality, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].paintQuality = q; save()
    }
    func setPaintSteps(_ n: Int, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].paintSteps = n; save()
    }
    func setPaintRes(_ n: Int, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].paintRes = n; save()
    }
    func setPaintTex(_ n: Int, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].paintTex = n; save()
    }
    func setPaintSuperres(_ on: Bool, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].paintSuperres = on; save()
    }
    func setPaintFaces(_ n: Int, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].paintFaces = n; save()
    }
    func setPaintSeed(_ s: UInt64?, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].paintSeed = s; save()
    }

    // MARK: - image input

    func setImage(fromURL src: URL, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        let ext = src.pathExtension.isEmpty ? "png" : src.pathExtension
        let dest = folder(for: id).appendingPathComponent("source.\(ext)")
        do {
            try FileManager.default.createDirectory(at: folder(for: id), withIntermediateDirectories: true)
            clearInputFiles(in: folder(for: id))
            try FileManager.default.copyItem(at: src, to: dest)
            projects[i].sourceImageName = dest.lastPathComponent
            applyImage(id)
        } catch {
            importErrors[id] = "Couldn't import image: \(error.localizedDescription)"
        }
    }

    func setImage(_ image: NSImage, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        guard let png = image.pngData() else {
            importErrors[id] = "Unsupported image."; return
        }
        let dest = folder(for: id).appendingPathComponent("source.png")
        do {
            try FileManager.default.createDirectory(at: folder(for: id), withIntermediateDirectories: true)
            clearInputFiles(in: folder(for: id))
            try png.write(to: dest)
            projects[i].sourceImageName = dest.lastPathComponent
            applyImage(id)
        } catch {
            importErrors[id] = "Couldn't import image: \(error.localizedDescription)"
        }
    }

    func setRemoveBackground(_ on: Bool, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        projects[i].removeBackground = on
        save()
        if projects[i].sourceImageName != nil { applyImage(id) }   // re-process
    }

    /// Produce the model input from the source image (optionally background-removed
    /// via an editable mask).
    private func applyImage(_ id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }),
              let srcName = projects[i].sourceImageName else { return }
        let dir = folder(for: id)
        let source = dir.appendingPathComponent(srcName)
        let input = dir.appendingPathComponent("input.png")
        let maskFile = dir.appendingPathComponent("mask.png")
        try? FileManager.default.removeItem(at: input)
        importErrors[id] = nil

        var wrote = false
        if projects[i].removeBackground, let original = BackgroundRemover.loadCGImage(source) {
            // an edited mask if present, else compute (and cache) the Vision mask
            var mask = BackgroundRemover.loadCGImage(maskFile)
            if mask == nil {
                mask = BackgroundRemover.visionMask(for: original)
                if let m = mask, let data = BackgroundRemover.pngData(m) { try? data.write(to: maskFile) }
            }
            if let mask, let cutout = BackgroundRemover.cutoutPNG(original: original, mask: mask) {
                wrote = (try? cutout.write(to: input)) != nil
            }
        }
        if !wrote {
            try? FileManager.default.removeItem(at: maskFile)
            if let cg = BackgroundRemover.loadCGImage(source), let png = BackgroundRemover.pngData(cg) {
                wrote = (try? png.write(to: input)) != nil   // upright (bakes EXIF orientation)
            } else if let img = NSImage(contentsOf: source), let png = img.pngData() {
                wrote = (try? png.write(to: input)) != nil
            }
        }
        guard wrote else {
            projects[i].inputImageName = nil   // input.png was removed above; don't leave a dangling ref
            inputVersions[id, default: 0] += 1
            save()
            importErrors[id] = "Couldn't process the image."
            return
        }
        projects[i].inputImageName = "input.png"
        projects[i].outputMeshName = nil
        inputVersions[id, default: 0] += 1   // force the left preview to reload from disk
        save()
        // Generation is started explicitly by the user (Start button).
    }

    /// Save a hand-edited mask and recomposite.
    func applyEditedMask(_ mask: CGImage, for id: Project.ID) {
        guard let i = projects.firstIndex(where: { $0.id == id }) else { return }
        if let data = BackgroundRemover.pngData(mask) {
            try? data.write(to: folder(for: id).appendingPathComponent("mask.png"))
        }
        projects[i].removeBackground = true
        save()
        applyImage(id)
    }

    /// The original image + current mask for the touch-up editor.
    func maskEditingInputs(for id: Project.ID) -> (original: CGImage, mask: CGImage)? {
        guard let project = projects.first(where: { $0.id == id }),
              let srcName = project.sourceImageName,
              let original = BackgroundRemover.loadCGImage(folder(for: id).appendingPathComponent(srcName))
        else { return nil }
        let maskFile = folder(for: id).appendingPathComponent("mask.png")
        guard let mask = BackgroundRemover.loadCGImage(maskFile) ?? BackgroundRemover.visionMask(for: original)
        else { return nil }
        return (original, mask)
    }

    // MARK: - shape run staging (files for one run; committed or discarded by the runtime)

    struct StagedShapeRun {
        let project: Project.ID
        let genID: UUID
        let mesh: URL
        var denseMesh: URL { mesh.deletingPathExtension().appendingPathExtension("dense.mesh") }
        let input: URL
        let extraViews: [String: URL]
        let source: URL?
        let mask: URL?
        let settings: RunSettings
        let autoPaintSettings: PaintSettings?
        /// The concrete seed this run uses (resolved from settings.seed or random).
        let seed: UInt64
        let removeBackground: Bool
        let startedAt: Date
    }

    enum StagingError: LocalizedError {
        case projectMissing
        case noInputImage
        case noShapeMesh
        case missingViews
        case missingPaintViews([String])
        case snapshotFailed(String)

        var errorDescription: String? {
            switch self {
            case .projectMissing: return "The project no longer exists."
            case .noInputImage: return "Add an image first."
            case .noShapeMesh: return "Generate a shape before painting."
            case .missingPaintViews(let views): return "Paint requires front, left, back and right references. Add: " + views.joined(separator: ", ") + "."
            case .missingViews: return "Add the left, back and right images first."
            case .snapshotFailed(let what): return "Couldn't snapshot \(what) for this run."
            }
        }
    }

    /// Snapshot the exact input used (image + source + mask) into per-run files,
    /// so a mid-run input change can't corrupt this version (§4.4 Preparing).
    func stageShapeRun(for id: Project.ID) throws -> StagedShapeRun {
        guard let project = projects.first(where: { $0.id == id }) else {
            throw StagingError.projectMissing
        }
        if project.autoPaint {
            let missing = missingPaintViews(for: project, newShape: true)
            guard missing.isEmpty else { throw StagingError.missingPaintViews(missing) }
        }
        guard let image = imageURL(for: project) else { throw StagingError.noInputImage }
        let settings = project.resolvedSettings
        var sourceViews: [String: URL] = [:]
        if settings.model == .multiview {
            for view in Self.requiredSideViews {
                guard let url = multiviewURL(view, for: project) else { throw StagingError.missingViews }
                sourceViews[view] = url
            }
            // Optional views are versioned for Paint only; ShapeEngine still consumes four cameras.
            for view in Self.paintOnlyViews {
                if let url = multiviewURL(view, for: project) { sourceViews[view] = url }
            }
        }

        if project.autoPaint && settings.model != .multiview {
            for key in Self.allExtraViews { sourceViews[key] = multiviewURL(key, for: project) }
        }
        let genID = UUID()
        let dir = folder(for: id)
        let output = dir.appendingPathComponent("gen_\(genID.uuidString).mesh")
        let genInput = dir.appendingPathComponent("gen_\(genID.uuidString)_input.png")
        try? FileManager.default.removeItem(at: output)
        try? FileManager.default.removeItem(at: genInput)
        do {
            try FileManager.default.copyItem(at: image, to: genInput)
        } catch {
            throw StagingError.snapshotFailed("the input image")
        }

        var extraViews: [String: URL] = [:]
        do {
            for (view, input) in sourceViews {
                let dest = dir.appendingPathComponent("gen_\(genID.uuidString)_\(view).png")
                try FileManager.default.copyItem(at: input, to: dest)
                extraViews[view] = dest
            }
        } catch {
            for url in [genInput] + Array(extraViews.values) { try? FileManager.default.removeItem(at: url) }
            throw StagingError.snapshotFailed("the multiview images")
        }

        // Snapshot the source + mask too, so this version's image can be re-edited.
        var genSource: URL?
        if let srcName = project.sourceImageName {
            let ext = (srcName as NSString).pathExtension.isEmpty ? "png" : (srcName as NSString).pathExtension
            let snap = dir.appendingPathComponent("gen_\(genID.uuidString)_source.\(ext)")
            if (try? FileManager.default.copyItem(at: dir.appendingPathComponent(srcName), to: snap)) != nil {
                genSource = snap
            }
        }
        var genMask: URL?
        let maskFile = dir.appendingPathComponent("mask.png")
        if FileManager.default.fileExists(atPath: maskFile.path) {
            let snap = dir.appendingPathComponent("gen_\(genID.uuidString)_mask.png")
            if (try? FileManager.default.copyItem(at: maskFile, to: snap)) != nil { genMask = snap }
        }

        clearStreamFiles(for: id)
        return StagedShapeRun(project: id, genID: genID, mesh: output, input: genInput,
                              extraViews: extraViews, source: genSource, mask: genMask, settings: settings,
                              autoPaintSettings: project.autoPaint ? project.resolvedPaintSettings : nil,
                              seed: settings.seed ?? UInt64.random(in: 0..<UInt64(UInt32.max)),
                              removeBackground: project.removeBackground, startedAt: Date())
    }

    /// Turn a finished run into a saved generation, selected for viewing.
    /// Returns an error message (and cleans up) if the output is unusable.
    func commitShapeRun(_ staged: StagedShapeRun, originalTriangleCount: Int? = nil) -> String? {
        guard let i = projects.firstIndex(where: { $0.id == staged.project }) else {
            discardShapeRun(staged)
            return "The project no longer exists."
        }
        // A 0-byte (or sub-header) file means a crash mid-write — discard it.
        let size = (try? staged.mesh.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        guard FileManager.default.fileExists(atPath: staged.mesh.path), size > 8 else {
            discardShapeRun(staged)
            return "The model didn't produce a valid mesh."
        }
        let s = staged.settings
        let actual = MeshDecimator.triangleCount(at: staged.mesh)
        if let cap = s.triangleLimit, actual.map({ $0 > cap }) ?? true {
            discardShapeRun(staged)
            return "The generated mesh exceeds the requested triangle limit or is invalid."
        }
        var gen = Generation(id: staged.genID, createdAt: staged.startedAt,
                             modelRaw: s.model.rawValue, quantRaw: s.quant.rawValue,
                             steps: s.steps, removeBackground: staged.removeBackground,
                             meshFileName: staged.mesh.lastPathComponent,
                             inputFileName: staged.input.lastPathComponent,
                             durationSeconds: Date().timeIntervalSince(staged.startedAt),
                             guidanceRaw: s.guidance, octreeRaw: s.octree,
                             seedRaw: staged.seed,
                             sourceFileName: staged.source?.lastPathComponent,
                             maskFileName: staged.mask?.lastPathComponent)
        if MeshDecimator.triangleCount(at: staged.denseMesh) != nil { gen.denseMeshFileName = staged.denseMesh.lastPathComponent }
        gen.triangleLimitRaw = s.triangleLimit
        gen.triangleCountRaw = actual
        gen.originalTriangleCountRaw = originalTriangleCount ?? actual
        gen.multiViewImagesRaw = staged.extraViews.mapValues { $0.lastPathComponent }
        projects[i].generations.append(gen)
        projects[i].selectedGenerationID = gen.id
        projects[i].outputMeshName = nil
        save()
        return nil
    }

    /// Drop a staged run's files (cancelled / failed) so they don't accumulate.
    func discardShapeRun(_ staged: StagedShapeRun) {
        for url in [staged.mesh, staged.denseMesh, staged.input, staged.source, staged.mask].compactMap({ $0 }) {
            try? FileManager.default.removeItem(at: url)
        }
        for url in staged.extraViews.values { try? FileManager.default.removeItem(at: url) }
        clearStreamFiles(for: staged.project)
    }

    // MARK: - paint run staging

    struct StagedPaintRun {
        let project: Project.ID
        let paintID: UUID
        /// The immutable shape generation being textured.
        let source: Generation
        let shapeMesh: URL
        let denseMesh: URL?
        let preservedUV: URL?
        let triangleLimit: Int?
        let referenceViews: [String: URL]
        let ownedReferenceViews: [URL]
        /// Where the §4.5 prep stage writes the QEM-decimated mesh when the shape
        /// exceeds the face budget. Exists only if decimation ran and succeeded: the
        /// engine paints `prepMesh` when present, else the original `shapeMesh`
        /// (slow-but-correct fallback). Per-run scratch — deleted on commit + discard.
        let prepMesh: URL
        let image: URL
        let outMesh: URL
        let outTexture: URL
        /// The metallic-roughness map, written by the PBR (Large) path only. Always
        /// staged; left unwritten (and required-absent at commit) for the Color path.
        let outMR: URL
        let settings: PaintSettings
        /// The concrete seed this run uses (resolved from settings.seed or random).
        let seed: UInt64
        let startedAt: Date

        /// A PBR (Large) run — produces the extra metallic-roughness map.
        var isPBR: Bool { settings.model == .large }

        /// The geometry the paint engine should consume.
        var engineMesh: URL {
            FileManager.default.fileExists(atPath: prepMesh.path) ? prepMesh : shapeMesh
        }
    }

    /// Resolve the shape to texture (the selected version, or the shape a selected
    /// paint version came from) and stage the output files.
    func stagePaintRun(for id: Project.ID, sourceShapeID: UUID? = nil, settingsOverride: PaintSettings? = nil) throws -> StagedPaintRun {
        guard let project = projects.first(where: { $0.id == id }) else {
            throw StagingError.projectMissing
        }
        let selected = sourceShapeID == nil ? project.currentGeneration :
            project.generations.first(where: { $0.id == sourceShapeID && $0.kind == .shape })
        guard let current = selected else { throw StagingError.noShapeMesh }
        let shape: Generation
        if current.kind == .shape {
            shape = current
        } else if let sid = current.sourceShapeID,
                  let s = project.generations.first(where: { $0.id == sid }) {
            shape = s
        } else {
            throw StagingError.noShapeMesh
        }
        let dir = folder(for: id)
        let meshURL = dir.appendingPathComponent(shape.meshFileName)
        guard FileManager.default.fileExists(atPath: meshURL.path) else {
            throw StagingError.noShapeMesh
        }
        let sources = paintSources(project, shape: shape, automatic: sourceShapeID != nil)
        let missing = Self.requiredPaintViews.filter { sources.urls[$0] == nil }
        guard missing.isEmpty, let image = sources.urls["front"] else {
            throw StagingError.missingPaintViews(missing)
        }
        for (key, url) in sources.urls {
            guard BackgroundRemover.loadCGImage(url) != nil else {
                throw StagingError.snapshotFailed("the " + key + " reference (unreadable image)")
            }
        }

        let importedLimit = shape.isImported ? project.triangleLimit : nil
        let preservedUV = shape.isImported && project.preserveImportedUV
            ? shape.importedUVFileName.map { dir.appendingPathComponent($0) } : nil
        if let uv = preservedUV {
            guard FileManager.default.fileExists(atPath: uv.path) else { throw StagingError.snapshotFailed("the original UVs") }
            if let limit = importedLimit, (shape.triangleCountRaw ?? 0) > limit {
                throw MeshImport.Failure.unsupported("turn off Preserve UVs to simplify this imported mesh")
            }
        }
        let paintID = UUID()
        let outMesh = dir.appendingPathComponent("painted_\(paintID.uuidString).tmesh")
        let outTex = dir.appendingPathComponent("painted_\(paintID.uuidString)_texture.png")
        let outMR = dir.appendingPathComponent("painted_\(paintID.uuidString)_mr.png")
        let prepMesh = dir.appendingPathComponent("painted_\(paintID.uuidString)_prep.mesh")
        try? FileManager.default.removeItem(at: outMesh)
        try? FileManager.default.removeItem(at: outTex)
        try? FileManager.default.removeItem(at: outMR)
        try? FileManager.default.removeItem(at: prepMesh)
        clearPaintStreamFiles(for: id)

        // Prefer the shape's immutable input snapshot; if it's missing, snapshot the
        // live image so a mid-paint input change can't corrupt this run.
        var paintInput = image
        if sources.live.contains("front") {
            let copy = dir.appendingPathComponent("painted_\(paintID.uuidString)_input.png")
            do { try FileManager.default.copyItem(at: image, to: copy); paintInput = copy }
            catch { throw StagingError.snapshotFailed("the paint input") }
        }
        var settings = settingsOverride ?? project.resolvedPaintSettings
        settings.diffusionReferences = settings.model == .large
        if settings.model == .small { settings.projectReferences = true }
        let dense = settings.denseBake ? shape.denseMeshFileName.map { dir.appendingPathComponent($0) } : nil
        var denseMesh = dense.flatMap { FileManager.default.fileExists(atPath: $0.path) ? $0 : nil }
        if shape.isImported, settings.denseBake, let limit = importedLimit,
           (shape.triangleCountRaw ?? 0) > limit { denseMesh = meshURL }
        var references = sources.urls
        references["front"] = paintInput
        var ownedReferences: [URL] = []
        do {
            for key in Self.allExtraViews where sources.live.contains(key) {
                guard let url = sources.urls[key] else { throw StagingError.missingPaintViews([key]) }
                let dest = dir.appendingPathComponent("painted_\(paintID.uuidString)_\(key).png")
                try FileManager.default.copyItem(at: url, to: dest)
                ownedReferences.append(dest)
                references[key] = dest
            }
        } catch {
            for url in ownedReferences { try? FileManager.default.removeItem(at: url) }
            if paintInput != image { try? FileManager.default.removeItem(at: paintInput) }
            throw StagingError.snapshotFailed("the supplied paint references")
        }
        return StagedPaintRun(project: id, paintID: paintID, source: shape,
                              shapeMesh: meshURL, denseMesh: denseMesh, preservedUV: preservedUV,
                              triangleLimit: shape.isImported ? importedLimit : shape.triangleLimitRaw, referenceViews: references, ownedReferenceViews: ownedReferences, prepMesh: prepMesh, image: paintInput,
                              outMesh: outMesh, outTexture: outTex, outMR: outMR,
                              settings: settings,
                              seed: settings.seed ?? UInt64.random(in: 0..<UInt64(UInt32.max)),
                              startedAt: Date())
    }

    /// Record a finished paint run as a saved generation. Returns an error message
    /// (and cleans up) if the outputs are unusable.
    func commitPaintRun(_ staged: StagedPaintRun) -> String? {
        guard let i = projects.firstIndex(where: { $0.id == staged.project }) else {
            discardPaintRun(staged)
            return "The project no longer exists."
        }
        // Require BOTH the mesh and the texture, each non-trivially sized (a crash
        // mid-write leaves a 0-byte file) before recording the version.
        func sized(_ url: URL) -> Bool {
            ((try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) > 8
        }
        guard sized(staged.outMesh), sized(staged.outTexture) else {
            discardPaintRun(staged)
            return "Paint didn't produce a usable texture."
        }
        // A PBR run must also produce the metallic-roughness map; without it the
        // version would silently degrade to Color at load/export time.
        if staged.isPBR, !sized(staged.outMR) {
            discardPaintRun(staged)
            return "PBR paint didn't produce a metallic-roughness map."
        }
        let src = staged.source
        let s = staged.settings
        let actual = MeshDecimator.triangleCount(at: staged.outMesh, textured: true)
        if src.isImported, let expected = src.triangleCountRaw,
           staged.triangleLimit.map({ $0 >= expected }) ?? true, actual != expected {
            discardPaintRun(staged)
            return "Painting changed the imported triangle count. The original mesh has been preserved."
        }
        if let cap = staged.triangleLimit, actual.map({ $0 > cap }) ?? true {
            discardPaintRun(staged)
            return "The painted mesh exceeds the source triangle limit or is invalid."
        }
        var gen = Generation(
            id: staged.paintID, createdAt: staged.startedAt,
            modelRaw: src.modelRaw, quantRaw: src.quantRaw, steps: src.steps,
            removeBackground: src.removeBackground,
            meshFileName: staged.outMesh.lastPathComponent,
            inputFileName: staged.image.lastPathComponent,
            durationSeconds: Date().timeIntervalSince(staged.startedAt),
            guidanceRaw: src.guidanceRaw, octreeRaw: src.octreeRaw,
            seedRaw: src.seedRaw,
            // Carry the shape's source/mask snapshots so restoring a paint version
            // rebuilds the same editable image set as restoring its source shape.
            sourceFileName: src.isImported ? staged.image.lastPathComponent : src.sourceFileName,
            maskFileName: src.maskFileName,
            paintedTextureFileName: staged.outTexture.lastPathComponent,
            paintedMRFileName: staged.isPBR ? staged.outMR.lastPathComponent : nil,
            kindRaw: "paint", sourceShapeID: src.id,
            paintModelRaw: s.model.rawValue,
            paintResRaw: s.res, paintStepsRaw: s.steps,
            paintTexRaw: s.tex, paintFacesRaw: s.faces, paintSuperresRaw: s.superres,
            paintSeedRaw: staged.seed)
        gen.importedOriginalFileName = src.importedOriginalFileName
        gen.importedUVFileName = src.importedUVFileName
        gen.paintPreservedUVRaw = staged.preservedUV != nil
        gen.paintProjectedReferencesRaw = s.projectReferences && !staged.referenceViews.isEmpty
        gen.paintOcclusionRepairUsedRaw = staged.settings.model == .large && staged.settings.repairOcclusions
        gen.paintDenseBakeUsedRaw = staged.denseMesh != nil
        gen.paintDiffusionReferenceCountRaw = s.diffusionReferences ? max(1, staged.referenceViews.count) : 1
        gen.triangleLimitRaw = staged.triangleLimit
        gen.triangleCountRaw = actual
        gen.originalTriangleCountRaw = src.originalTriangleCountRaw
        if staged.referenceViews.isEmpty {
            gen.multiViewImagesRaw = src.multiViewImagesRaw
        } else {
            // Keep the exact references actually used by this paint version.
            gen.multiViewImagesRaw = staged.referenceViews.filter { $0.key != "front" }
                .mapValues { $0.lastPathComponent }
        }
        projects[i].generations.append(gen)
        projects[i].selectedGenerationID = gen.id
        try? FileManager.default.removeItem(at: staged.prepMesh)   // per-run scratch
        save()
        return nil
    }

    func discardPaintRun(_ staged: StagedPaintRun) {
        try? FileManager.default.removeItem(at: staged.outMesh)
        try? FileManager.default.removeItem(at: staged.outTexture)
        try? FileManager.default.removeItem(at: staged.outMR)
        try? FileManager.default.removeItem(at: staged.prepMesh)
        for url in staged.ownedReferenceViews { try? FileManager.default.removeItem(at: url) }
        // Remove the per-run input snapshot only if we created one (it lives in
        // the project folder with the painted_ prefix).
        if staged.image.lastPathComponent == "painted_\(staged.paintID.uuidString)_input.png" {
            try? FileManager.default.removeItem(at: staged.image)
        }
        clearPaintStreamFiles(for: staged.project)
    }

    // MARK: - persistence

    private func load() {
        guard let data = try? Data(contentsOf: indexFile) else { return }   // first launch, no file
        guard let decoded = try? JSONDecoder().decode([Project].self, from: data) else {
            // Don't silently wipe everything on a malformed file: preserve it for recovery
            // before the next save() overwrites projects.json.
            let backup = indexFile.deletingPathExtension()
                .appendingPathExtension("corrupt-\(Int(Date().timeIntervalSince1970)).json")
            try? FileManager.default.copyItem(at: indexFile, to: backup)
            return
        }
        projects = decoded.sorted { $0.createdAt > $1.createdAt }
        selection = projects.first?.id

        // Migrate a legacy single output.mesh into the generations list, so an
        // existing project's result becomes its first saved version.
        var healed = false
        for i in projects.indices {
            if projects[i].generations.isEmpty {
                let dir = folder(for: projects[i].id)
                let legacy = dir.appendingPathComponent("output.mesh")
                if FileManager.default.fileExists(atPath: legacy.path) {
                    func snapshot(_ name: String?, as base: String) -> String? {
                        guard let name, !name.isEmpty else { return nil }
                        let src = dir.appendingPathComponent(name)
                        guard FileManager.default.fileExists(atPath: src.path) else { return nil }
                        let ext = (name as NSString).pathExtension.isEmpty ? "png" : (name as NSString).pathExtension
                        let snap = dir.appendingPathComponent("\(base).\(ext)")
                        try? FileManager.default.removeItem(at: snap)
                        return (try? FileManager.default.copyItem(at: src, to: snap)) != nil ? snap.lastPathComponent : nil
                    }
                    let inputName = snapshot(projects[i].inputImageName, as: "gen_legacy_input") ?? ""
                    let sourceName = snapshot(projects[i].sourceImageName, as: "gen_legacy_source")
                    let maskName = FileManager.default.fileExists(atPath: dir.appendingPathComponent("mask.png").path)
                        ? snapshot("mask.png", as: "gen_legacy_mask") : nil
                    let gen = Generation(id: UUID(), createdAt: projects[i].createdAt,
                                         modelRaw: projects[i].shapeModel.rawValue,
                                         quantRaw: projects[i].quantization.rawValue,
                                         steps: projects[i].shapeModel.defaultSteps,
                                         removeBackground: projects[i].removeBackground,
                                         meshFileName: "output.mesh",
                                         inputFileName: inputName,
                                         durationSeconds: nil,
                                         sourceFileName: sourceName,
                                         maskFileName: maskName)
                    projects[i].generations = [gen]
                    projects[i].selectedGenerationID = gen.id
                    projects[i].outputMeshName = nil
                    healed = true
                }
            }
        }
        if healed { save() }
        sweepOrphanGenFiles()
    }

    /// Delete gen_*.mesh / gen_*_input.png files no Generation references — orphans
    /// left by a crash or a cancelled run whose worker wrote after cleanup.
    private func sweepOrphanGenFiles() {
        let fm = FileManager.default
        for project in projects {
            let dir = folder(for: project.id)
            guard let items = try? fm.contentsOfDirectory(atPath: dir.path) else { continue }
            var referenced = Set<String>()
            for gen in project.generations {
                referenced.formUnion((gen.multiViewImagesRaw ?? [:]).values)
                for name in [gen.meshFileName, gen.inputFileName, gen.sourceFileName, gen.maskFileName, gen.denseMeshFileName, gen.importedOriginalFileName, gen.importedUVFileName,
                             gen.paintedMeshFileName, gen.paintedTextureFileName, gen.paintedMRFileName]
                    .compactMap({ $0 }).filter({ !$0.isEmpty }) {
                    referenced.insert(name)
                }
            }
            for item in items where (item.hasPrefix("gen_") || item.hasPrefix("painted_"))
                && !referenced.contains(item) {
                try? fm.removeItem(at: dir.appendingPathComponent(item))
            }
        }
    }

    private func save() {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(projects) {
            try? data.write(to: indexFile)
        }
    }

    private func nextUntitledName() -> String {
        let base = "Untitled"
        let used = Set(projects.map(\.name))
        if !used.contains(base) { return base }
        var n = 2
        while used.contains("\(base) \(n)") { n += 1 }
        return "\(base) \(n)"
    }
}
