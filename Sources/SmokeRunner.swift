import AppKit
import Foundation
import UniformTypeIdentifiers
import HunyuanPaintMLX

/// Env-triggered self-drive harness (DESIGN.md §8.4). When `MODELR_UI_SMOKE=1`,
/// the app walks its own real flow — onboarding → project → import image →
/// generate → paint → export GLB — capturing its window at key states, then
/// exits 0. Any failure prints to stderr and exits nonzero. No external UI
/// driving is involved: the runner dispatches the same events the UI would.
///
/// Environment:
///   MODELR_UI_SMOKE=1            enable
///   MODELR_SMOKE_OUT=<dir>       artifacts (screenshots + exported GLB); required
///   MODELR_SMOKE_MODEL=small|large   shape+paint pair (default small)
///   MODELR_SMOKE_IMAGE=<png>     demo image to import (required unless download mode)
///   MODELR_SMOKE_IMPORT=<root>   folder holding <root>/{shape-small,…} weight
///                                bundles; onboarding is completed by importing
///                                the needed pair from here ("import mode")
///   MODELR_SMOKE_DOWNLOAD=<slug> download-only mode: install one model through
///                                the real DownloadManager (resume-aware), then
///                                exit — exercises §4.3 against the live repo
@MainActor
enum SmokeRunner {
    private static let env = ProcessInfo.processInfo.environment

    static var isRequested: Bool { env["MODELR_UI_SMOKE"] == "1" }

    private static var started = false
    static func startIfRequested(runtime: AppRuntime) {
        guard isRequested, !started else { return }
        started = true
        Task { @MainActor in
            do {
                try await run(runtime: runtime)
                log("PASS")
                exit(0)
            } catch {
                capture("99-failure")
                FileHandle.standardError.write(Data("[smoke] FAIL: \(error.localizedDescription)\n".utf8))
                exit(1)
            }
        }
    }

    private struct SmokeError: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    private static func fail(_ message: String) -> SmokeError { SmokeError(message: message) }

    private static func log(_ message: String) {
        print("[smoke] \(message)")
        fflush(stdout)
    }

    /// GPU-only regression with no diffusion weights: project four to six cutouts of
    /// distinct colors from a denser source onto a triangulated low-poly box.
    private static func projectionSmoke() throws {
        let v: [Float] = [-1,-1,-1, 1,-1,-1, 1,1,-1, -1,1,-1,
                          -1,-1,1, 1,-1,1, 1,1,1, -1,1,1]
        let f: [UInt32] = [0,2,1,0,3,2, 4,5,6,4,6,7, 0,1,5,0,5,4,
                           3,7,6,3,6,2, 0,4,7,0,7,3, 1,2,6,1,6,5]
        let low = LoadedMesh(vertices: v, faces: f)
        // Split each face into three around its center; identical surface, more triangles.
        var dv = v, df: [UInt32] = []
        for i in stride(from: 0, to: f.count, by: 3) {
            let a = f[i], b = f[i+1], c = f[i+2], mid = UInt32(dv.count/3)
            for k in 0..<3 { dv.append((v[Int(a)*3+k] + v[Int(b)*3+k] + v[Int(c)*3+k])/3) }
            df += [a,b,mid,b,c,mid,c,a,mid]
        }
        let high = LoadedMesh(vertices: dv, faces: df)
        var refs: [String: String] = [:]
        for (key, color) in [("front", NSColor.red), ("left", .green), ("back", .blue), ("right", .yellow), ("top", .magenta), ("bottom", .cyan)] {
            let image = NSImage(size: NSSize(width: 64, height: 64))
            image.lockFocus()
            color.setFill()
            NSRect(x: 8, y: 8, width: 48, height: 48).fill()
            image.unlockFocus()
            guard let png = image.pngData() else { throw fail("Couldn't create reference fixture") }
            let url = outDir.appendingPathComponent("reference-\(key).png")
            try png.write(to: url)
            refs[key] = url.path
        }
        let pipe = PaintPipeline(weightsRoot: "", tex: 128, superRes: false)
        // Preserve the original four-view behavior, and independently exercise both
        // optional cameras (top-only, bottom-only, then all six).
        let combinations: [[String]] = env["MODELR_SMOKE_IMPORTED_UV"] == "1" ? [] : [[], ["top"], ["bottom"], ["top", "bottom"]]
        for optional in combinations {
            let selected = refs.filter { !["top", "bottom"].contains($0.key) || optional.contains($0.key) }
            guard let r = try pipe.projectRGB(mesh: low, denseMesh: high, referencePaths: selected),
                  r.faces.count == f.count else { throw fail("Projection did not preserve the low-poly face count") }
            let suffix = optional.isEmpty ? "four" : optional.joined(separator: "-")
            try r.albedoPNG.write(to: outDir.appendingPathComponent("projection-\(suffix).png"))
            guard let bitmap = NSBitmapImageRep(data: r.albedoPNG) else { throw fail("Invalid atlas PNG") }
            var hits = [Int](repeating: 0, count: 6)
            for y in 0..<bitmap.pixelsHigh { for x in 0..<bitmap.pixelsWide {
                guard let color = bitmap.colorAt(x: x, y: y)?.usingColorSpace(.deviceRGB) else { continue }
                let r = color.redComponent, g = color.greenComponent, b = color.blueComponent
                if r > 0.65 && r > g + 0.3 && r > b + 0.3 { hits[0] += 1 }
                if g > 0.65 && g > r + 0.3 && g > b + 0.3 { hits[1] += 1 }
                if b > 0.65 && b > r + 0.3 && b > g + 0.3 { hits[2] += 1 }
                if r > 0.65 && g > 0.65 && min(r,g) > b + 0.3 { hits[3] += 1 }
                if r > 0.65 && b > 0.65 && min(r,b) > g + 0.3 { hits[4] += 1 }
                if g > 0.65 && b > 0.65 && min(g,b) > r + 0.3 { hits[5] += 1 }
            } }
            guard hits.prefix(4).allSatisfy({ $0 > 100 }),
                  (!optional.contains("top") || hits[4] > 100),
                  (!optional.contains("bottom") || hits[5] > 100) else {
                throw fail("Projection colors missing for \(suffix): \(hits)")
            }
            log("Projection \(suffix): dense \(high.faceCount) → low \(low.faceCount) triangles, color pixels \(hits)")
        }
        // Existing UV layout: bake a single reference while retaining all input
        // vertex/face/UV arrays byte-for-byte, including UV seam duplicates.
        var existingVertices: [Float] = [], existingFaces: [UInt32] = [], existingUV: [Float] = []
        for i in stride(from: 0, to: f.count, by: 3) {
            let face = i/3, base = UInt32(existingVertices.count/3)
            let x = Float(face % 4) * 0.25 + 0.02, y = Float(face / 4) / 3 + 0.02
            for j in 0..<3 {
                let v0 = Int(f[i+j])*3
                existingVertices += Array(v[v0..<v0+3])
            }
            existingFaces += [base,base+1,base+2]
            existingUV += [x,y, x+0.20,y, x,y+0.26]
        }
        let existing = LoadedMesh(vertices: existingVertices, faces: existingFaces, uvs: existingUV)
        guard let front = refs["front"],
              let painted = try pipe.projectRGB(mesh: existing, referencePaths: ["front": front]),
              painted.vertices == existingVertices, painted.faces == existingFaces, painted.uvs == existingUV else {
            throw fail("Imported UVs or geometry were changed")
        }
        try painted.albedoPNG.write(to: outDir.appendingPathComponent("projection-preserved-uv.png"))
        log("Projection imported UV: one reference, \(painted.faces.count / 3) unchanged triangles, exact UV coordinates")

    }

    // MARK: - main walk

    private static func run(runtime: AppRuntime) async throws {
        guard let outPath = env["MODELR_SMOKE_OUT"], !outPath.isEmpty else {
            throw fail("MODELR_SMOKE_OUT is required")
        }
        outDir = URL(fileURLWithPath: outPath, isDirectory: true)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

        if env["MODELR_SMOKE_PROJECTION"] == "1" {
            try projectionSmoke()
            return
        }

        // 1. Boot settles (scan → migrate → onboarding|ready).
        try await waitUntil("boot", 30) {
            runtime.state.phase == .onboarding || runtime.state.phase == .ready
        }
        log("boot: phase=\(runtime.state.phase)")

        if let slug = env["MODELR_SMOKE_DOWNLOAD"], !slug.isEmpty {
            try await runDownloadMode(runtime: runtime, slug: slug)
            return
        }

        if env["MODELR_SMOKE_TRELLIS_REVIEW"] == "1" {
            try await trellisReview(runtime: runtime)
            return
        }

        if env["MODELR_SMOKE_TRELLIS"] == "1" {
            try await trellisSmoke(runtime: runtime)
            return
        }

        let modelChoice = env["MODELR_SMOKE_MODEL"] ?? "small"
        guard modelChoice == "small" || modelChoice == "large" else {
            throw fail("MODELR_SMOKE_MODEL must be small or large (got \(modelChoice))")
        }
        let shapeModel: ShapeModel = modelChoice == "large" ? .large : .small
        let paintModel: PaintModel = modelChoice == "large" ? .large : .small
        let needed = [shapeModel.modelID, paintModel.modelID]

        // 2. Onboarding: capture the sheet, then complete it in import mode —
        //    weights come from a local folder through the real import/verify path
        //    (the import runs whether or not onboarding appeared, so a warm
        //    container can still add a missing pair).
        let onboardingShown = runtime.state.phase == .onboarding
        if onboardingShown {
            await settle()
            capture("01-onboarding")
        }
        if let importRoot = env["MODELR_SMOKE_IMPORT"] {
            let root = URL(fileURLWithPath: importRoot, isDirectory: true)
            for model in needed where !runtime.state.installState(model).isInstalled {
                log("importing \(model.rawValue) from \(root.path)")
                runtime.importWeights(model, from: root.appendingPathComponent(model.slug))
                try await waitUntil("import \(model.rawValue)", 1800) {
                    switch runtime.state.installState(model) {
                    case .installed, .failed: return true
                    default: return false
                    }
                }
                if case .failed(let message) = runtime.state.installState(model) {
                    throw fail("import \(model.rawValue) failed: \(message)")
                }
                log("imported \(model.rawValue)")
            }
        }
        if onboardingShown {
            runtime.dispatch(.onboardingSkipped)
            try await waitUntil("onboarding complete", 10) { runtime.state.phase == .ready }
            log("onboarding: complete")
        }

        for model in needed where !runtime.state.installState(model).isInstalled {
            throw fail("\(model.rawValue) is not installed; set MODELR_SMOKE_IMPORT or preinstall")
        }

        // 3. Project + demo image.
        guard let imagePath = env["MODELR_SMOKE_IMAGE"], !imagePath.isEmpty else {
            throw fail("MODELR_SMOKE_IMAGE is required")
        }
        let store = runtime.store
        let project = store.newProject()
        store.rename(project.id, to: "Smoke \(modelChoice)")
        store.setShapeModel(shapeModel, for: project.id)
        store.setPaintModel(paintModel, for: project.id)
        store.setImage(fromURL: URL(fileURLWithPath: imagePath), for: project.id)
        if let importError = store.importErrors[project.id] {
            throw fail("image import failed: \(importError)")
        }
        guard store.project(project.id)?.inputImageName != nil else {
            throw fail("image import produced no input.png")
        }
        log("project: created, image imported, model=\(modelChoice)")

        // 4. Generate (shape).
        runtime.requestGenerate(project.id)
        var capturedGenerating = false
        try await waitUntil("shape run", 1800) {
            let state = runtime.state.shapeState(project.id)
            if case .denoising = state, !capturedGenerating,
               runtime.shapePreviews[project.id] != nil {
                capturedGenerating = true
                capture("02-generating-preview")
            }
            if case .failed(let stage, let message) = state {
                lastFailure = "shape failed at \(stage): \(message)"
                return true
            }
            return state == .idle && store.project(project.id)?.currentGeneration?.kind == .shape
        }
        if let failure = lastFailure { throw fail(failure) }
        if !capturedGenerating { log("note: shape finished before a preview frame was captured") }
        guard let shapeGen = store.project(project.id)?.currentGeneration, shapeGen.kind == .shape else {
            throw fail("no shape generation was committed")
        }
        log(String(format: "shape: committed in %.1fs (seed %@)",
                   shapeGen.durationSeconds ?? -1,
                   shapeGen.seedRaw.map(String.init) ?? "?"))
        await settle()
        capture("03-shape-done")

        // 5. Paint.
        runtime.requestPaint(project.id)
        var capturedPainting = false
        try await waitUntil("paint run", 3600) {
            let state = runtime.state.paintState(project.id)
            if case .denoising = state, !capturedPainting,
               runtime.paintViewPreviews[project.id] != nil {
                capturedPainting = true
                capture("04-painting-views")
            }
            if case .failed(let stage, let message) = state {
                lastFailure = "paint failed at \(stage): \(message)"
                return true
            }
            return state == .idle && store.project(project.id)?.currentGeneration?.kind == .paint
        }
        if let failure = lastFailure { throw fail(failure) }
        guard let paintGen = store.project(project.id)?.currentGeneration, paintGen.kind == .paint else {
            throw fail("no paint generation was committed")
        }
        log(String(format: "paint: committed in %.1fs (PBR %@)",
                   paintGen.durationSeconds ?? -1, paintGen.isPBR ? "yes" : "no"))
        if paintModel == .large && !paintGen.isPBR {
            throw fail("large paint committed without a metallic-roughness map")
        }
        await settle()
        capture("05-painted")

        // 6. Export GLB (same MeshExporter call the export menu makes).
        guard let projectNow = store.project(project.id),
              let content = store.currentViewerContent(for: projectNow) else {
            throw fail("no viewer content to export")
        }
        let dest = outDir.appendingPathComponent("modelr-\(modelChoice)-painted.glb")
        switch content {
        case .pbrMesh(let mesh, let albedo, let mr, let normal):
            try MeshExporter.export(meshURL: mesh, texture: albedo, metallicRoughness: mr, normal: normal,
                                    format: .glb, to: dest)
        case .texturedMesh(let mesh, let tex):
            try MeshExporter.export(meshURL: mesh, texture: tex, format: .glb, to: dest)
        case .mesh, .points:
            throw fail("viewer content is untextured after paint — expected a textured mesh")
        }
        let bytes = (try? dest.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        guard bytes > 8 else { throw fail("exported GLB is empty") }
        log("export: \(dest.lastPathComponent) (\(bytes) bytes)")
        capture("06-exported")
    }

    /// Reopen the completed fixture and capture the actual app UI after allowing
    /// its asynchronous SceneKit load to finish; no new generation.
    private static func trellisReview(runtime: AppRuntime) async throws {
        guard let id = env["MODELR_SMOKE_PROJECT_ID"].flatMap(UUID.init(uuidString:)),
              let project = runtime.store.project(id), project.currentGeneration?.paintModel == .trellis else {
            throw fail("TRELLIS review fixture missing")
        }
        let store = runtime.store
        store.selection = id
        try await Task.sleep(nanoseconds: 5_000_000_000)
        capture("painted")
        NotificationCenter.default.post(name: Notification.Name("ModelrSmokePaintSettings"), object: nil)
        try await Task.sleep(nanoseconds: 1_000_000_000)
        capture("paint-settings", includeVisibleWindows: true)
        if let source = env["MODELR_SMOKE_NORMAL_PNG"], let gen = project.currentGeneration {
            try store.setNormalMap(URL(fileURLWithPath: source), generation: gen.id, for: id)
            guard let now = store.project(id),
                  case let .pbrMesh(mesh, base, mr, normal?)? = store.currentViewerContent(for: now) else {
                throw fail("Manual normal map attachment failed")
            }
            try MeshExporter.export(meshURL: mesh, texture: base, metallicRoughness: mr, normal: normal,
                                    format: .glb, to: outDir.appendingPathComponent("manual-normal-test.glb"))
            try store.setNormalMap(nil, generation: gen.id, for: id)
            guard !FileManager.default.fileExists(atPath: normal.path) else { throw fail("Normal map removal left unreferenced file") }
            log("Manual normal PNG attachment, GLB export and removal: PASS")
        }
    }

    /// Runs the real reducer / engines / storage and export in an isolated
    /// project root. With an existing selected Paint version, reuse its exact
    /// UV receiver; otherwise generate Shape Multiview first.
    private static func trellisSmoke(runtime: AppRuntime) async throws {
        if runtime.state.phase == .onboarding { runtime.dispatch(.onboardingSkipped) }
        if !runtime.state.installState(.paintTrellis).isInstalled,
           let folder = env["MODELR_SMOKE_TRELLIS_WEIGHTS"] {
            runtime.importWeights(.paintTrellis, from: URL(fileURLWithPath: folder))
            try await waitUntil("link weights", 300) {
                switch runtime.state.installState(.paintTrellis) {
                case .installed, .failed: return true
                default: return false
                }
            }
        }
        guard runtime.state.installState(.paintTrellis).isInstalled else {
            throw fail("TRELLIS weights missing: \(runtime.state.installState(.paintTrellis))")
        }
        let store = runtime.store
        let id: UUID
        if let existing = env["MODELR_SMOKE_PROJECT_ID"].flatMap(UUID.init(uuidString:)) {
            guard store.project(existing) != nil else { throw fail("fixture project not found") }
            id = existing
            store.selection = id
        } else {
            guard let folder = env["MODELR_SMOKE_REFERENCES"] else { throw fail("missing reference directory") }
            let root = URL(fileURLWithPath: folder)
            guard runtime.state.installState(.shapeMultiview).isInstalled else { throw fail("Shape Multiview missing") }
            let project = store.newProject()
            id = project.id
            store.rename(id, to: "STEP 3 smoke")
            store.setShapeModel(.multiview, for: id)
            store.setTriangleLimit(1000, for: id)
            store.setImage(fromURL: root.appendingPathComponent("front.png"), for: id)
            for view in ["left","back","right","top","bottom"] {
                let url = root.appendingPathComponent(view + ".png")
                if FileManager.default.fileExists(atPath: url.path) { store.setMultiviewImage(fromURL: url, view: view, for: id) }
            }
            runtime.requestGenerate(id)
            try await waitUntil("real Shape Multiview", 1800) {
                let state = runtime.state.shapeState(id)
                if case .failed(let stage, let message) = state { lastFailure = "\(stage): \(message)"; return true }
                return state == .idle && store.project(id)?.currentGeneration?.kind == .shape
            }
            if let lastFailure { throw fail(lastFailure) }
            log("Shape Multiview committed")
            capture("shape-done")
        }
        store.setPaintModel(.trellis, for: id)
        if let seed = env["MODELR_SMOKE_TRELLIS_SEED"].flatMap(UInt64.init) { store.setPaintSeed(seed, for: id) }
        let before = store.project(id)?.currentGeneration?.id
        runtime.requestPaint(id)
        var last = ""
        var stopped = false
        try await waitUntil("real TRELLIS Paint", 7200) {
            let state = runtime.state.paintState(id)
            let current = String(describing: state)
            if current != last { log("TRELLIS: " + current); last = current }
            if case .denoising(let step, _) = state, !stopped {
                let cancelAt = env["MODELR_STEP4_CANCEL_AFTER_STEP"].flatMap(Int.init)
                if env["MODELR_SMOKE_CANCEL"] == "1" || (cancelAt.map { step >= $0 } ?? false) {
                    stopped = true
                    runtime.cancelPaint(id)
                }
            }
            if case .failed(let stage, let message) = state { lastFailure = "\(stage): \(message)"; return true }
            if stopped && state == .idle { return true }
            return state == .idle && store.project(id)?.currentGeneration?.id != before
        }
        if let lastFailure { throw fail(lastFailure) }
        if stopped {
            guard store.project(id)?.currentGeneration?.id == before else { throw fail("cancel committed output") }
            log("cancel completed without new generation")
            return
        }
        guard let project = store.project(id), let gen = project.currentGeneration,
              gen.paintModel == .trellis, gen.isPBR,
              case let .pbrMesh(mesh, base, mr, _)? = store.currentViewerContent(for: project) else {
            throw fail("TRELLIS PBR output missing")
        }
        let destination = outDir.appendingPathComponent("trellis.glb")
        try MeshExporter.export(meshURL: mesh, texture: base, metallicRoughness: mr, format: .glb, to: destination)
        log("TRELLIS exported \(gen.triangleCountRaw ?? -1) triangles / seed \(gen.paintSeedRaw ?? 0)")
        capture("trellis-done")
    }

    // MARK: - download-only mode (§4.3 against the live repo)

    private static func runDownloadMode(runtime: AppRuntime, slug: String) async throws {
        guard let model = ModelID(rawValue: slug) else {
            throw fail("MODELR_SMOKE_DOWNLOAD must be one of \(ModelID.allCases.map(\.rawValue))")
        }
        if runtime.state.phase == .onboarding {
            await settle()
            capture("01-onboarding")
            runtime.dispatch(.onboardingSkipped)
            try await waitUntil("onboarding complete", 10) { runtime.state.phase == .ready }
        }
        let initial = runtime.state.installState(model)
        log("download \(slug): initial state \(describe(initial))")
        switch initial {
        case .installed:
            log("download \(slug): already installed")
            return
        case .paused:
            runtime.resumeInstall(model)
        default:
            runtime.install(model)
        }

        var lastLogged = ""
        var lastProgressLog = Date.distantPast
        try await waitUntil("download \(slug)", 7200) {
            let state = runtime.state.installState(model)
            let line = describe(state)
            if case .downloading(let p) = state {
                // First progress line after a resume shows fileBytes > 0 — the
                // §4.3 Range-resume evidence.
                if line != lastLogged || Date().timeIntervalSince(lastProgressLog) > 5 {
                    log("download \(slug): file \(p.fileIndex)/\(p.fileCount) \(p.currentFileName) \(p.fileBytes)/\(p.fileTotal) total \(p.totalBytes)/\(p.totalExpected)")
                    lastProgressLog = Date()
                }
            } else if line != lastLogged {
                log("download \(slug): \(line)")
            }
            lastLogged = line
            switch state {
            case .installed, .failed: return true
            default: return false
            }
        }
        if case .failed(let message) = runtime.state.installState(model) {
            throw fail("download \(slug) failed: \(message)")
        }
        log("download \(slug): installed (size + sha256 verified)")
    }

    private static func describe(_ state: ModelInstallState) -> String {
        switch state {
        case .notInstalled: return "notInstalled"
        case .queued: return "queued"
        case .downloading(let p): return "downloading(file \(p.fileIndex)/\(p.fileCount))"
        case .paused(let bytes): return "paused(resumeBytes: \(bytes))"
        case .verifying: return "verifying"
        case .installed: return "installed"
        case .failed(let m): return "failed(\(m))"
        }
    }

    // MARK: - plumbing

    private static var outDir = URL(fileURLWithPath: NSTemporaryDirectory())
    private static var lastFailure: String?

    /// Poll on the main actor until `condition` or timeout.
    private static func waitUntil(_ what: String, _ timeout: TimeInterval,
                                  _ condition: () -> Bool) async throws {
        let deadline = Date().addingTimeInterval(timeout)
        while !condition() {
            guard Date() < deadline else { throw fail("timed out waiting for \(what) (\(Int(timeout))s)") }
            try? await Task.sleep(nanoseconds: 250_000_000)
        }
    }

    /// Give SwiftUI a couple of runloop turns so the state just reached is on screen.
    private static func settle() async {
        for _ in 0..<3 { try? await Task.sleep(nanoseconds: 150_000_000) }
    }

    /// Self-capture the app's own window (allowed without screen-recording
    /// permission for windows this process owns). Falls back to a view snapshot
    /// if the CG capture is unavailable.
    private static func capture(_ name: String, includeVisibleWindows: Bool = false) {
        guard let window = NSApp.windows.first(where: { $0.isVisible && $0.contentView != nil })
            ?? NSApp.windows.first else {
            log("capture \(name): no window")
            return
        }
        // Composite the window with any attached sheet (a sheet is its own child
        // NSWindow, so a single-window capture would show only the dimmed parent).
        var windowIDs: [CGWindowID] = [CGWindowID(window.windowNumber)]
        if let sheet = window.attachedSheet {
            windowIDs.append(CGWindowID(sheet.windowNumber))
        }
        if includeVisibleWindows {
            for other in NSApp.windows where other.isVisible && other !== window {
                let id = CGWindowID(other.windowNumber)
                if !windowIDs.contains(id) { windowIDs.append(id) }
            }
        }
        // CGWindowListCreateImageFromArray wants raw window IDs in the CFArray
        // (not boxed numbers); first element = topmost, so the sheet leads.
        var rawIDs = windowIDs.reversed().map { UnsafeRawPointer(bitPattern: UInt($0)) }
        let idArray = CFArrayCreate(kCFAllocatorDefault, &rawIDs, rawIDs.count, nil)
        var cg = idArray.flatMap {
            CGImage(windowListFromArrayScreenBounds: .null, windowArray: $0,
                    imageOption: [.boundsIgnoreFraming, .bestResolution])
        }
        if cg == nil {
            cg = CGWindowListCreateImage(.null, .optionIncludingWindow,
                                         CGWindowID(window.windowNumber),
                                         [.boundsIgnoreFraming, .bestResolution])
        }
        if cg == nil, let view = window.contentView,
           let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) {
            view.cacheDisplay(in: view.bounds, to: rep)
            cg = rep.cgImage
        }
        guard let image = cg else {
            log("capture \(name): failed")
            return
        }
        let url = outDir.appendingPathComponent("\(name).png")
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            log("capture \(name): destination failed")
            return
        }
        CGImageDestinationAddImage(dest, image, nil)
        CGImageDestinationFinalize(dest)
        log("capture \(name): \(image.width)x\(image.height) -> \(url.lastPathComponent)")
    }
}
