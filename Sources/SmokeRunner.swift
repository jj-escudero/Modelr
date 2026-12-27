import AppKit
import Foundation
import UniformTypeIdentifiers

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

    // MARK: - main walk

    private static func run(runtime: AppRuntime) async throws {
        guard let outPath = env["MODELR_SMOKE_OUT"], !outPath.isEmpty else {
            throw fail("MODELR_SMOKE_OUT is required")
        }
        outDir = URL(fileURLWithPath: outPath, isDirectory: true)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)



        // 1. Boot settles (scan → migrate → onboarding|ready).
        try await waitUntil("boot", 30) {
            runtime.state.phase == .onboarding || runtime.state.phase == .ready
        }
        log("boot: phase=\(runtime.state.phase)")

        if env["MODELR_STEP5D_SHAPE_ONLY"] == "1" || env["MODELR_STEP6_SHAPE_ONLY"] == "1" {
            try await shapeOnly(runtime: runtime)
            return
        }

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

        try await trellisSmoke(runtime: runtime)
    }

    /// Real Shape engine and exporter in an isolated smoke project. STEP 5D
    /// keeps its one-view defaults; STEP 6 can exercise four authentic views
    /// and the exact parameters of an archived regression case.
    private static func shapeOnly(runtime: AppRuntime) async throws {
        if runtime.state.phase == .onboarding { runtime.dispatch(.onboardingSkipped) }
        guard runtime.state.installState(.shapeMultiview).isInstalled,
              let source = env["MODELR_SMOKE_IMAGE"] else { throw fail("Multiview weights or reference missing") }
        let fourViews = env["MODELR_STEP6_SHAPE_ONLY"] == "1"
        let budget = fourViews ? (env["MODELR_STEP6_TRIANGLES"].flatMap(Int.init) ?? 4000) : 4000
        let steps = fourViews ? (env["MODELR_STEP6_STEPS"].flatMap(Int.init) ?? 20) : 20
        let seed = fourViews ? (env["MODELR_STEP6_SEED"].flatMap(UInt64.init) ?? 20261226) : 20261226
        let store = runtime.store
        let p = store.newProject()
        store.rename(p.id, to: fourViews ? "STEP6 four-view geometry" : "STEP5D single reference")
        store.setShapeModel(.multiview, for: p.id)
        store.setImage(fromURL: URL(fileURLWithPath: source), for: p.id)
        if fourViews {
            guard let folder = env["MODELR_SMOKE_REFERENCES"] else { throw fail("Four-view reference folder missing") }
            for view in ["left", "back", "right"] {
                let url = URL(fileURLWithPath: folder).appendingPathComponent(view + ".png")
                guard FileManager.default.fileExists(atPath: url.path) else { throw fail("Missing reference: " + view) }
                store.setMultiviewImage(fromURL: url, view: view, for: p.id)
            }
        }
        store.setTriangleLimit(budget, for: p.id)
        store.setAdvancedMode(true, for: p.id)
        store.setSteps(steps, for: p.id)
        store.setSeed(seed, for: p.id)
        log("Shape requested")
        runtime.requestGenerate(p.id)
        var previous = ""
        try await waitUntil("real Multiview Shape", 3600) {
            let state = runtime.state.shapeState(p.id)
            let current = String(describing: state)
            if current != previous { log("Shape: " + current); previous = current }
            if case .failed(let stage, let message) = state { lastFailure = "\(stage): \(message)"; return true }
            return state == .idle && store.project(p.id)?.currentGeneration?.kind == .shape
        }
        if let lastFailure { throw fail(lastFailure) }
        guard let project = store.project(p.id), let gen = project.currentGeneration,
              gen.shapeModel == .multiview,
              let mesh = store.meshURL(for: project), let faces = gen.triangleCountRaw,
              faces <= budget,
              Set(gen.multiViewImagesRaw?.keys.map { $0 } ?? []) == (fourViews ? Set(["left", "back", "right"]) : Set<String>()) else {
            throw fail("Multiview output or triangle limit invalid")
        }
        try MeshExporter.export(meshURL: mesh, texture: nil, format: .glb, to: outDir.appendingPathComponent("shape.glb"))
        if env["MODELR_SMOKE_QUADS"] == "1" {
            try MeshExporter.export(meshURL: mesh, texture: nil, format: .usda, to: outDir.appendingPathComponent("shape-quads.usda"))
        }
        log("Shape exported \(faces) triangles; original \(gen.originalTriangleCountRaw ?? -1); generation \(gen.durationSeconds ?? -1)s")
        capture("shape-done")
    }

    /// Reopen the completed fixture and capture the actual app UI after allowing
    /// its asynchronous SceneKit load to finish; no new generation.
    private static func trellisReview(runtime: AppRuntime) async throws {
        guard let id = env["MODELR_SMOKE_PROJECT_ID"].flatMap(UUID.init(uuidString:)),
              let project = runtime.store.project(id), project.currentGeneration?.paintModel != nil else {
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
        let paintModel: PaintModel = env["MODELR_SMOKE_PAINT_ENGINE"] == "smd" ? .smd : .trellis
        let modelID = paintModel.modelID
        if !runtime.state.installState(modelID).isInstalled,
           let folder = env["MODELR_SMOKE_TRELLIS_WEIGHTS"] {
            runtime.importWeights(modelID, from: URL(fileURLWithPath: folder))
            try await waitUntil("import weights", 300) {
                switch runtime.state.installState(modelID) {
                case .installed, .failed: return true
                default: return false
                }
            }
        }
        guard runtime.state.installState(modelID).isInstalled else {
            throw fail("Paint weights missing: \(runtime.state.installState(modelID))")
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
        store.setPaintModel(paintModel, for: id)
        if let seed = env["MODELR_SMOKE_TRELLIS_SEED"].flatMap(UInt64.init) { store.setPaintSeed(seed, for: id) }
        let before = store.project(id)?.currentGeneration?.id
        log("Paint requested: \(paintModel.label)")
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
              gen.paintModel == paintModel, gen.isPBR,
              case let .pbrMesh(mesh, base, mr, normal)? = store.currentViewerContent(for: project) else {
            throw fail("TRELLIS PBR output missing")
        }
        let destination = outDir.appendingPathComponent("trellis.glb")
        try MeshExporter.export(meshURL: mesh, texture: base, metallicRoughness: mr, normal: normal, format: .glb, to: destination)
        if env["MODELR_SMOKE_QUADS"] == "1" {
            try MeshExporter.export(meshURL: mesh, texture: base, metallicRoughness: mr, normal: normal,
                                    format: .usda, to: outDir.appendingPathComponent("trellis-quads.usda"),
                                    sourceShape: store.shapeMeshURL(for: project))
        }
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
