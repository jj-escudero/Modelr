import SwiftUI
import AppKit
import UniformTypeIdentifiers

@main
struct ModelrMultiviewApp: App {
    var body: some Scene {
        WindowGroup("Modelr Multiview — prototipo") { MultiviewView() }
            .defaultSize(width: 720, height: 560)
    }
}

struct MultiviewView: View {
    @State private var front: URL?
    @State private var left: URL?
    @State private var back: URL?
    @State private var right: URL?
    @State private var weights: URL?
    @State private var running = false
    @State private var process: Process?
    @State private var log = "Selecciona cuatro imágenes y el checkpoint Hunyuan3D-2mv."
    @State private var seed = "42"
    @State private var steps = "50"

    var body: some View {
        VStack(alignment: .leading, spacing: 15) {
            Text("Hunyuan3D-2mv · cuatro vistas").font(.title2.bold())
            Text("Prototipo independiente: no modifica los proyectos de Modelr. Usa imágenes recortadas o transparentes.")
                .foregroundStyle(.secondary)
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 10) {
                imageRow("Frontal", selection: $front)
                imageRow("Izquierda del objeto", selection: $left)
                imageRow("Posterior", selection: $back)
                imageRow("Derecha del objeto", selection: $right)
                GridRow {
                    Text("Pesos 2mv").frame(width: 145, alignment: .leading)
                    Text(weights?.lastPathComponent ?? "Sin seleccionar").lineLimit(1).frame(maxWidth: .infinity, alignment: .leading)
                    Button("Seleccionar…") { weights = chooseFile(types: [.init(filenameExtension: "safetensors")!]) }
                }
            }.disabled(running)
            HStack {
                Text("Pasos:"); TextField("50", text: $steps).frame(width: 60)
                Text("Semilla:"); TextField("42", text: $seed).frame(width: 100)
                Spacer()
                if running { Button("Cancelar") { process?.terminate() } }
                Button("Generar GLB…", action: generate).buttonStyle(.borderedProminent)
                    .disabled(running || [front, left, back, right, weights].contains(where: { $0 == nil }))
            }
            ScrollView { Text(log).font(.system(.caption, design: .monospaced)).frame(maxWidth: .infinity, alignment: .leading).textSelection(.enabled) }
                .padding(8).background(.quaternary, in: RoundedRectangle(cornerRadius: 8))
        }.padding(20)
    }

    func imageRow(_ title: String, selection: Binding<URL?>) -> some View {
        GridRow {
            Text(title).frame(width: 145, alignment: .leading)
            Text(selection.wrappedValue?.lastPathComponent ?? "Sin seleccionar").lineLimit(1).frame(maxWidth: .infinity, alignment: .leading)
            Button("Seleccionar…") { selection.wrappedValue = chooseFile(types: [.image]) }
        }
    }
    func chooseFile(types: [UTType]) -> URL? {
        let panel = NSOpenPanel(); panel.allowedContentTypes = types; panel.allowsMultipleSelection = false
        return panel.runModal() == .OK ? panel.url : nil
    }
    func generate() {
        guard let front, let left, let back, let right, let weights else { return }
        guard let n = Int(steps), (1...200).contains(n), UInt64(seed) != nil else {
            log = "Pasos o semilla no válidos."; return
        }
        let panel = NSSavePanel(); panel.allowedContentTypes = [.init(filenameExtension: "glb")!]
        panel.nameFieldStringValue = "multiview.glb"
        guard panel.runModal() == .OK, let output = panel.url else { return }
        guard !FileManager.default.fileExists(atPath: output.path) else {
            log = "El archivo ya existe. Elige un nombre nuevo para no sobrescribirlo."; return
        }
        let executable = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().appendingPathComponent("modelr-mv")
        let task = Process(); task.executableURL = executable
        task.arguments = ["--weights", weights.path, "--front", front.path, "--left", left.path,
                          "--back", back.path, "--right", right.path, "--output", output.path,
                          "--steps", steps, "--seed", seed]
        let pipe = Pipe(); task.standardOutput = pipe; task.standardError = pipe
        log = "Iniciando…\n"; running = true; process = task
        pipe.fileHandleForReading.readabilityHandler = { handle in
            let data = handle.availableData
            guard !data.isEmpty, let text = String(data: data, encoding: .utf8) else { return }
            DispatchQueue.main.async { log += text }
        }
        task.terminationHandler = { p in
            DispatchQueue.main.async {
                running = false; process = nil
                log += p.terminationStatus == 0 ? "\nFinalizado.\n" : "\nProceso detenido o fallido (\(p.terminationStatus)).\n"
            }
        }
        do { try task.run() } catch { pipe.fileHandleForReading.readabilityHandler = nil; running = false; process = nil; log = "No se pudo iniciar: \(error.localizedDescription)" }
    }
}
