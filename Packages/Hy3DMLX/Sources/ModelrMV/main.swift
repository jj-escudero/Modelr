import Foundation
import CoreGraphics
import ImageIO
import Hy3DMLX

// A deliberately separate test driver: no user project data or original Modelr install is touched.
let usage = """
Usage: modelr-mv --weights CHECKPOINT --front IMAGE --left IMAGE --back IMAGE --right IMAGE --output FILE.glb [--steps N] [--seed N] [--resolution N]
The checkpoint must be Hunyuan3D-2mv in safetensors format, with its config.yaml beside it.
"""
func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("Error: \(message)\n\(usage)\n".utf8))
    exit(1)
}
let args = Array(CommandLine.arguments.dropFirst())
if args == ["--help"] { print(usage); exit(0) }
guard args.count % 2 == 0 else { fail("Each option needs a value.") }
let allowed: Set<String> = ["--weights", "--front", "--left", "--back", "--right", "--output", "--steps", "--seed", "--resolution"]
var options: [String: String] = [:]
for i in stride(from: 0, to: args.count, by: 2) {
    let key = args[i]
    guard allowed.contains(key), options[key] == nil else { fail("Unknown or repeated option: \(key)") }
    options[key] = args[i + 1]
}
@MainActor func required(_ key: String) -> String {
    guard let value = options[key], !value.isEmpty else { fail("Missing \(key).") }
    return value
}
let weights = URL(fileURLWithPath: required("--weights"))
let output = URL(fileURLWithPath: required("--output"))
guard output.pathExtension.lowercased() == "glb" else { fail("Output must be a .glb file.") }
guard !FileManager.default.fileExists(atPath: output.path) else { fail("Output already exists; choose a new path.") }
guard FileManager.default.fileExists(atPath: weights.path) else { fail("Checkpoint not found.") }
let config = weights.deletingLastPathComponent().appendingPathComponent("config.yaml")
guard let configText = try? String(contentsOf: config, encoding: .utf8),
      configText.contains("DinoImageEncoderMV") else { fail("The checkpoint needs its multiview config.yaml.") }
let rawSteps = options["--steps"] ?? "50", rawSeed = options["--seed"] ?? "42"
let rawResolution = options["--resolution"] ?? "256"
guard let steps = Int(rawSteps), (1...200).contains(steps),
      let seed = UInt64(rawSeed), let resolution = Int(rawResolution), (32...512).contains(resolution) else {
    fail("Invalid steps, seed or resolution.")
}
var images: [ShapeGenerator.View: CGImage] = [:]
for (option, view) in [("--front", ShapeGenerator.View.front), ("--left", .left),
                       ("--back", .back), ("--right", .right)] {
    let path = required(option)
    guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { fail("Cannot read \(option) image.") }
    images[view] = image
}
do {
    print("Loading Hunyuan3D-2mv…")
    let generator = try ShapeGenerator(weightsURL: weights)
    guard generator.supportsMultiview else { fail("Checkpoint configuration is not multiview.") }
    guard let mesh = generator.generate(views: images, steps: steps, seed: seed, resolution: resolution,
                                        onProgress: { p in print("\(p.stage): \(Int(p.fraction * 100))%") }) else {
        fail("Generation failed.")
    }
    guard !mesh.vertices.isEmpty, !mesh.faces.isEmpty else { fail("The generated mesh is empty.") }
    let temporary = output.deletingLastPathComponent().appendingPathComponent(".modelr-mv-\(UUID().uuidString).glb")
    defer { try? FileManager.default.removeItem(at: temporary) }
    try GLB.write(mesh, to: temporary)
    // moveItem refuses to overwrite an existing destination, including a race after validation.
    try FileManager.default.moveItem(at: temporary, to: output)
    print("Saved \(output.path) (\(mesh.vertices.count) vertices, \(mesh.faces.count) faces)")
} catch { fail(error.localizedDescription) }
