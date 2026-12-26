import SwiftUI

@main
struct ModelrApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @State private var runtime = AppRuntime()
    /// The normal editor incurs continuous AppKit/SwiftUI layout work even
    /// with the preview paused. Detach it while native Paint owns Metal; the
    /// lightweight screen shows real progress without competing with inference.
    private var nativeFocusJob: JobKey? {
        let env = ProcessInfo.processInfo.environment
        if SmokeRunner.isRequested, env["MODELR_STEP4_DIAGNOSTIC_LAYOUT"] == "baseline" { return nil }
        return runtime.state.nativePaintGPUOwner
    }

    var body: some Scene {
        WindowGroup {
            // Stable outer view: a smoke task must not be re-started when the
            // expensive editor is removed and restored during native Paint.
            ZStack {
                if let key = nativeFocusJob {
                    NativePaintFocusView(runtime: runtime, projectID: key.project)
                } else {
                    ContentView()
                }
            }
            .environment(runtime)
            .environment(runtime.store)
            .frame(minWidth: 480, minHeight: 480)
            .task {
                runtime.bootIfNeeded()
                SmokeRunner.startIfRequested(runtime: runtime)
            }
        }
        .defaultSize(width: 1180, height: 760)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("New Project") { runtime.store.newProject() }
                    .keyboardShortcut("n", modifiers: .command)
            }
            CommandMenu("Generate") {
                Button("Generate / Regenerate Shape") {
                    if let id = runtime.store.selection { runtime.requestGenerate(id) }
                }
                .keyboardShortcut("r", modifiers: .command)
                .disabled(runtime.store.selection == nil)

                Button("Paint Texture") {
                    if let id = runtime.store.selection { runtime.requestPaint(id) }
                }
                .keyboardShortcut("p", modifiers: [.command, .shift])
                .disabled(runtime.store.selection == nil)

                Divider()

                Button("Stop") {
                    if let key = nativeFocusJob {
                        runtime.cancelPaint(key.project)
                    } else if let id = runtime.store.selection {
                        runtime.cancelShape(id)
                        runtime.cancelPaint(id)
                    }
                }
                .keyboardShortcut(".", modifiers: .command)
                .disabled(nativeFocusJob == nil && runtime.store.selection == nil)

                Divider()

                Button("Manage Models…") { runtime.showModelManager() }
            }
        }

        Settings {
            SettingsView()
                .environment(runtime)
                .task { runtime.bootIfNeeded() }
        }
    }
}

/// A low-overhead progress screen: no SceneKit view, hosted toolbar items,
/// timeline animations or continuously refreshed layout. Stop uses the existing
/// state machine, and the editor returns automatically on completion.
private struct NativePaintFocusView: View {
    let runtime: AppRuntime
    let projectID: UUID

    var body: some View {
        let job = runtime.state.paint[projectID]
        let state = job?.state ?? .idle
        let label: String = {
            switch state {
            case .rendering: return "Encoding Shape & references"
            case .denoising(let k, let n): return "Denoising · \(k)/\(n)"
            case .decoding: return "Decoding PBR field"
            case .baking: return "Baking UV atlas"
            default: return AppReducer.paintStageLabel(state)
            }
        }()
        VStack(spacing: 18) {
            Image(systemName: "cpu")
                .font(.system(size: 48, weight: .light))
                .foregroundStyle(.secondary)
            Text("\(runtime.lastPaintRunDetails[projectID]?.model ?? "TRELLIS.2") Paint").font(.title2.weight(.semibold))
            Text(runtime.store.project(projectID)?.name ?? "Project")
                .font(.headline)
            Text("Local Metal · 1024 inference · 2048 PBR atlas")
                .font(.caption).foregroundStyle(.secondary)
            Text(label).font(.callout.weight(.medium))
            if let fraction = job?.fraction {
                ProgressView(value: fraction).frame(width: 260)
            } else {
                Capsule().fill(Color.secondary.opacity(0.25)).frame(width: 260, height: 4)
            }
            Button("Stop", systemImage: "stop.fill") { runtime.cancelPaint(projectID) }
                .disabled(job?.isCancellable != true)
            Text("Editor and 3D preview paused to reserve resources for Paint. They resume automatically.")
                .font(.caption).foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
        }
        .padding(32)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

/// Legacy generation runs in-process; the experimental native Paint engine
/// also owns a subprocess that must be stopped on ordinary app termination.
final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationWillTerminate(_ notification: Notification) { TrellisEngine.stopOnQuit() }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}
