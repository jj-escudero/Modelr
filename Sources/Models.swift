import Foundation

/// The shape checkpoint to generate with (DESIGN.md §2): Small = 2mini (0.6B,
/// 30-step CFG), Large = 2.0-turbo (1.1B distilled, 8-step consistency).
enum ShapeModel: String, CaseIterable, Identifiable {
    case small, large, multiview

    var id: String { rawValue }

    var label: String {
        switch self {
        case .small: return "Small"
        case .large: return "Large"
        case .multiview: return "Multiview"
        }
    }

    var detail: String {
        switch self {
        case .small: return "2mini · 0.6B · fastest"
        case .large: return "2.0 turbo · 1.1B · best detail"
        case .multiview: return "Hunyuan3D-2mv · 4 views"
        }
    }

    var modelID: ModelID {
        switch self {
        case .small: return .shapeSmall
        case .large: return .shapeLarge
        case .multiview: return .shapeMultiview
        }
    }

    /// Distilled (turbo) checkpoints run a consistency schedule in far fewer steps.
    var defaultSteps: Int {
        switch self {
        case .small: return 30
        case .large: return 8
        case .multiview: return 30
        }
    }

    /// Migration-aware decoding: projects saved before the 2×2 lineup carry the
    /// old four-value raws (mini/miniTurbo → small; standard/standardTurbo → large).
    init(legacyRaw: String?) {
        switch legacyRaw {
        case "small", "mini", "miniTurbo": self = .small
        case "large", "standard", "standardTurbo": self = .large
        case "multiview": self = .multiview
        default: self = .small
        }
    }
}

/// The two supported texture-only engines. Older raw values select the original
/// quality engine for future runs; historical generation metadata stays intact.
enum PaintModel: String, CaseIterable, Identifiable {
    case trellis, smd

    var id: String { rawValue }
    var label: String { self == .trellis ? "TRELLIS.2" : "SMD-TRELLIS.2" }
    var detail: String { self == .trellis ? "Quality · 12 steps" : "Fast · 4 distilled steps" }
    var steps: Int { self == .trellis ? 12 : 4 }
    var modelID: ModelID { self == .trellis ? .paintTrellis : .paintSMD }
    init(legacyRaw: String?) { self = legacyRaw.flatMap(Self.init(rawValue:)) ?? .trellis }
}

/// Weight quantization of the DiT + DINO block linears (VAE always stays fp16).
enum Quantization: String, CaseIterable, Identifiable {
    case full, int8, int4

    var id: String { rawValue }

    var label: String {
        switch self {
        case .full: return "Full"
        case .int8: return "8-bit"
        case .int4: return "4-bit"
        }
    }

    var detail: String {
        switch self {
        case .full: return "fp16 · best quality"
        case .int8: return "near-lossless"
        case .int4: return "smallest · faster"
        }
    }

    /// Engine value for quantize (0 = off).
    var flag: Int {
        switch self {
        case .full: return 0
        case .int8: return 8
        case .int4: return 4
        }
    }

    /// Smaller/faster → best-quality ordering for the slider.
    static let ordered: [Quantization] = [.int4, .int8, .full]
}

/// Normal-mode effort ladder: one slider bundling steps + octree for the chosen
/// model (the model itself is a separate Small/Large picker per DESIGN.md §5).
/// Quantization is fixed at 8-bit in normal mode.
enum QualityPreset: String, CaseIterable, Identifiable {
    case fastest, fast, balanced, high, max

    var id: String { rawValue }

    var label: String {
        switch self {
        case .fastest:  return "Fastest"
        case .fast:     return "Fast"
        case .balanced: return "Balanced"
        case .high:     return "High"
        case .max:      return "Max"
        }
    }

    /// Denoise steps scale with the model's schedule (CFG vs consistency).
    func steps(for model: ShapeModel) -> Int {
        let index = Self.ordered.firstIndex(of: self) ?? 2
        switch model {
        case .small, .multiview: return [12, 20, 30, 40, 50][index]
        case .large: return [4, 6, 8, 10, 12][index]
        }
    }

    var octree: Int {
        switch self {
        case .fastest:  return 192
        case .fast:     return 256
        case .balanced: return 256
        case .high:     return 320
        case .max:      return 384
        }
    }

    func detail(for model: ShapeModel) -> String {
        "\(steps(for: model)) steps · grid \(octree)"
    }

    static let ordered: [QualityPreset] = [.fastest, .fast, .balanced, .high, .max]
    static let octreeStops = [128, 192, 256, 320, 384, 448, 512]
}

/// The fully-resolved parameters for one run (from normal preset or advanced
/// fields). `seed` nil = pick a random seed at staging time (it's recorded on
/// the Generation either way — reproducibility is part of determinism, §3).
struct RunSettings {
    let model: ShapeModel
    let quant: Quantization
    let steps: Int
    let guidance: Double
    let octree: Int
    let seed: UInt64?
    let triangleLimit: Int?
}

/// Immutable Paint contract, independent of obsolete legacy quality settings.
struct PaintSettings {
    let model: PaintModel
    let seed: UInt64?
    var res: Int { 1024 }
    var steps: Int { model.steps }
    var tex: Int { 2048 }
}

/// Whether a saved version is an untextured shape or a textured paint result.
enum GenerationKind: String, Codable { case shape, paint }

/// A single image → 3D shape project. Persisted as JSON; its files live in a
/// per-project folder under Application Support.
struct Project: Identifiable, Codable, Hashable {
    let id: UUID
    var name: String
    var createdAt: Date
    var multiViewImagesRaw: [String: String]?
    var sourceImageName: String?   // the original imported image
    var inputImageName: String?    // processed image fed to the model (e.g. bg-removed)
    var outputMeshName: String?    // legacy single output (migrated into generations)
    var modelRaw: String?
    var quantRaw: String?
    var removeBackgroundRaw: Bool?
    var generationsRaw: [Generation]?
    var selectedGenerationID: UUID?
    var advancedModeRaw: Bool?
    var qualityRaw: String?
    var stepsRaw: Int?
    var guidanceRaw: Double?
    var octreeRaw: Int?
    var seedRaw: UInt64?
    var triangleLimitRaw: Int?
    var autoPaintRaw: Bool?
    var paintModelRaw: String?
    var paintSeedRaw: UInt64?
    var importedMeshNameRaw: String?
    var preserveImportedUVRaw: Bool?

    init(id: UUID = UUID(), name: String, createdAt: Date = Date()) {
        self.id = id
        self.name = name
        self.createdAt = createdAt
    }

    var isImportedMesh: Bool { importedMeshNameRaw != nil }
    var importedHasUV: Bool { generations.contains { $0.kind == .shape && $0.importedUVFileName != nil } }
    var preserveImportedUV: Bool {
        get { preserveImportedUVRaw ?? importedHasUV }
        set { preserveImportedUVRaw = newValue }
    }

    var removeBackground: Bool {
        get { removeBackgroundRaw ?? false }
        set { removeBackgroundRaw = newValue }
    }

    /// All saved generations, oldest → newest.
    var generations: [Generation] {
        get { generationsRaw ?? [] }
        set { generationsRaw = newValue }
    }

    /// The generation currently shown in the viewer (selected, else the newest).
    var currentGeneration: Generation? {
        if let id = selectedGenerationID, let g = generations.first(where: { $0.id == id }) { return g }
        return generations.last
    }

    /// Migration-aware (old four-value raws map onto Small/Large).
    var shapeModel: ShapeModel {
        get {
            let model = ShapeModel(legacyRaw: modelRaw)
            return model == .small ? .multiview : model
        }
        set { modelRaw = newValue.rawValue }
    }

    var paintModel: PaintModel {
        get { PaintModel(legacyRaw: paintModelRaw) }
        set { paintModelRaw = newValue.rawValue }
    }

    var quantization: Quantization {
        get { quantRaw.flatMap(Quantization.init(rawValue:)) ?? .full }
        set { quantRaw = newValue.rawValue }
    }

    var advancedMode: Bool {
        get { advancedModeRaw ?? false }
        set { advancedModeRaw = newValue }
    }
    var quality: QualityPreset {
        get { qualityRaw.flatMap(QualityPreset.init(rawValue:)) ?? .fast }
        set { qualityRaw = newValue.rawValue }
    }
    var steps: Int {
        get { stepsRaw ?? shapeModel.defaultSteps }
        set { stepsRaw = newValue }
    }
    var guidance: Double {
        get { guidanceRaw ?? 5.0 }
        set { guidanceRaw = newValue }
    }
    var octree: Int {
        get { octreeRaw ?? 256 }
        set { octreeRaw = newValue }
    }
    /// nil = a fresh random seed per run (the resolved value is recorded).
    var seed: UInt64? {
        get { seedRaw }
        set { seedRaw = newValue }
    }

    /// nil means keep the original generated geometry.
    var triangleLimit: Int? {
        get { triangleLimitRaw.flatMap { $0 >= 100 ? $0 : nil } }
        set { triangleLimitRaw = newValue.map { min(max($0, 100), 2_000_000) } }
    }
    var autoPaint: Bool {
        get { autoPaintRaw ?? false }
        set { autoPaintRaw = newValue }
    }

    /// Effective run parameters from the current mode (normal preset or advanced fields).
    var resolvedSettings: RunSettings {
        if advancedMode {
            return RunSettings(model: shapeModel, quant: quantization, steps: steps,
                               guidance: guidance, octree: octree, seed: seed, triangleLimit: triangleLimit)
        }
        let p = quality
        return RunSettings(model: shapeModel, quant: .int8, steps: p.steps(for: shapeModel),
                           guidance: 5.0, octree: p.octree, seed: nil, triangleLimit: triangleLimit)
    }

    // MARK: paint config

    /// nil = a fresh random seed per paint run (the resolved value is recorded).
    var paintSeed: UInt64? {
        get { paintSeedRaw }
        set { paintSeedRaw = newValue }
    }

    var resolvedPaintSettings: PaintSettings {
        PaintSettings(model: paintModel, seed: paintSeed)
    }

}

/// One saved model output, with the settings + input that produced it. Immutable.
struct Generation: Identifiable, Codable, Hashable {
    let id: UUID
    var createdAt: Date
    var modelRaw: String
    var quantRaw: String
    var steps: Int
    var removeBackground: Bool
    var meshFileName: String        // gen_<id>.mesh
    var inputFileName: String       // snapshot of the input that was fed to the model
    var durationSeconds: Double?
    var guidanceRaw: Double? = nil
    var octreeRaw: Int? = nil
    var seedRaw: UInt64? = nil          // the seed this run actually used
    var sourceFileName: String? = nil   // original image snapshot (for re-editing)
    var maskFileName: String? = nil     // mask snapshot (nil if no background removal)
    var triangleLimitRaw: Int? = nil
    var triangleCountRaw: Int? = nil
    var originalTriangleCountRaw: Int? = nil
    var denseMeshFileName: String? = nil
    var importedOriginalFileName: String? = nil
    var importedUVFileName: String? = nil
    var paintPreservedUVRaw: Bool? = nil
    var paintDiffusionReferenceCountRaw: Int? = nil
    var paintProjectedReferencesRaw: Bool? = nil
    var paintOcclusionRepairUsedRaw: Bool? = nil
    var paintDenseBakeUsedRaw: Bool? = nil
    var multiViewImagesRaw: [String: String]? = nil
    var paintedMeshFileName: String? = nil    // (legacy) textured .tmesh
    var paintedTextureFileName: String? = nil // for a paint version: the baked albedo/base-color
    var paintedNormalFileName: String? = nil // optional user-provided tangent-space PNG
    var paintedMRFileName: String? = nil      // for a PBR version: the metallic-roughness map
    var kindRaw: String? = nil          // shape (default) or paint
    var sourceShapeID: UUID? = nil      // for a paint version: the shape it textured
    var paintModelRaw: String? = nil
    var paintResRaw: Int? = nil
    var paintStepsRaw: Int? = nil
    var paintTexRaw: Int? = nil
    var paintFacesRaw: Int? = nil
    var paintSuperresRaw: Bool? = nil
    var paintSeedRaw: UInt64? = nil     // the seed this paint run actually used

    var isImported: Bool { importedOriginalFileName != nil }
    var kind: GenerationKind { GenerationKind(rawValue: kindRaw ?? "shape") ?? .shape }
    var isPainted: Bool { kind == .paint }
    /// A PBR paint version — it carries a metallic-roughness map alongside the
    /// albedo. Drives physically-based viewer lighting, the two-texture GLB export,
    /// and the history "PBR" badge.
    var isPBR: Bool { kind == .paint && paintedMRFileName != nil }
    var paintModel: PaintModel? { paintModelRaw.flatMap(PaintModel.init(rawValue:)) }
    var paintModelLabel: String {
        if let paintModel { return paintModel.label }
        return paintModelRaw == "large" ? "PBR (legacy)" : "Color (legacy)"
    }

    var shapeModel: ShapeModel { ShapeModel(legacyRaw: modelRaw) }
    var quantization: Quantization { Quantization(rawValue: quantRaw) ?? .full }
    var guidance: Double { guidanceRaw ?? 5.0 }
    var octree: Int { octreeRaw ?? 256 }
}
