import Foundation

/// The four installable models (DESIGN.md §2).
enum ModelID: String, CaseIterable, Codable, Hashable, Identifiable, Sendable {
    case shapeSmall = "shape-small"
    case shapeLarge = "shape-large"
    case shapeMultiview = "shape-multiview"
    case paintTrellis = "paint-trellis"
    case paintSMD = "paint-smd"

    // Historical IDs are kept only to decode legacy install intents/migrate old weights.
    static var allCases: [ModelID] { [.shapeSmall, .shapeLarge, .shapeMultiview, .paintTrellis, .paintSMD] }
    var isNativePaint: Bool { self == .paintTrellis || self == .paintSMD }

    var id: String { rawValue }

    /// Directory name under `Application Support/Modelr/models/` (§2.3).
    var slug: String { rawValue }

    var kind: EngineKind {
        switch self {
        case .shapeSmall, .shapeLarge, .shapeMultiview: return .shape
        case .paintTrellis, .paintSMD: return .paint
        }
    }
}

/// One file in a model's weight bundle. Download correctness = size + sha256 match.
struct CatalogFile: Hashable, Sendable {
    /// Path relative to both the HF repo root and the local install dir.
    let path: String
    let bytes: Int64
    let sha256: String
}

struct CatalogModel: Sendable {
    let id: ModelID
    let displayName: String
    let detail: String
    /// HuggingFace repo id (owned/curated — byte layout is a contract we control).
    let repo: String
    /// Pinned revision; nil resolves to `main` until the upload pins a commit.
    let revision: String?
    let files: [CatalogFile]

    var totalBytes: Int64 { files.reduce(0) { $0 + $1.bytes } }

    /// Resolve the download URL for one file.
    func remoteURL(for file: CatalogFile) -> URL {
        let rev = revision ?? "main"
        return URL(string: "https://huggingface.co/\(repo)/resolve/\(rev)/\(file.path)?download=true")!
    }
}

/// Static, baked manifest (DESIGN.md §2.2): repo ids and file-level byte sizes +
/// sha256 digests for every model. No runtime manifest fetch.
///
/// REGENERATION: the constants below are generated from `model_manifest.json`
/// at the repo root (produced at HF upload time from the staged bundles).
/// To regenerate after re-uploading weights, run:
///
///     swift scripts/gen_catalog.swift model_manifest.json
///
/// and replace the `all` array below with its output.
enum ModelCatalog {
    private static let records: [CatalogModel] = [
        CatalogModel(
            id: .paintTrellis, displayName: "Paint · TRELLIS.2",
            detail: "12 steps · four/six views · 1024 / 2048 atlas",
            repo: "", revision: nil,
            files: [
                CatalogFile(path: "dinov3.gguf", bytes: 606_773_440, sha256: "b2e84087aebeb06440da4f5970413153f7f27f71ede7bab993e82accd839d936"),
                CatalogFile(path: "shape_enc.gguf", bytes: 709_034_016, sha256: "12537fb8dfb976a557d7b07cd4be3d058af6b9bdf9f89a363d01a771e50bb528"),
                CatalogFile(path: "tex_dec.gguf", bytes: 948_713_888, sha256: "858d1e0079254e1d1f0596d7fa3a747d21bfe80f83d810e735a1e0b9db550322"),
                CatalogFile(path: "tex_flow_1024.gguf", bytes: 2_586_734_336, sha256: "c0a51917c1e5a9dad4d8a49cdf47553e21fd47716d46e53c5f44fcc7bf7f3af1"),
            ]),
        CatalogModel(
            id: .paintSMD, displayName: "Paint · SMD-TRELLIS.2",
            detail: "4 distilled steps · four/six views · 1024 / 2048 atlas",
            repo: "", revision: nil,
            files: [
                CatalogFile(path: "dinov3.gguf", bytes: 606_773_440, sha256: "b2e84087aebeb06440da4f5970413153f7f27f71ede7bab993e82accd839d936"),
                CatalogFile(path: "shape_enc.gguf", bytes: 709_034_016, sha256: "12537fb8dfb976a557d7b07cd4be3d058af6b9bdf9f89a363d01a771e50bb528"),
                CatalogFile(path: "tex_dec.gguf", bytes: 948_713_888, sha256: "858d1e0079254e1d1f0596d7fa3a747d21bfe80f83d810e735a1e0b9db550322"),
                CatalogFile(path: "tex_flow_1024.gguf", bytes: 2_586_735_264, sha256: "54d941ce0fa585b493973e0137878ad3d0cef742a78b34a56832ffb34ef544c3"),
            ]),
        CatalogModel(
            id: .shapeMultiview,
            displayName: "Shape · Multiview",
            detail: "Hunyuan3D-2mv · 4 views",
            repo: "tencent/Hunyuan3D-2mv",
            revision: "0876605",
            files: [
                CatalogFile(path: "hunyuan3d-dit-v2-mv/config.yaml", bytes: 1_608,
                            sha256: "315fd5bf601d1d103130b9fda202f1bd28eda495e68ed1621bc823d5519c5e5b"),
                CatalogFile(path: "hunyuan3d-dit-v2-mv/model.fp16.safetensors", bytes: 4_928_151_562,
                            sha256: "d36f5881bcdc56726b73e517cd444c13c60732431622da7268145355c8d38e9c"),
            ]),
        CatalogModel(
            id: .shapeSmall,
            displayName: "Shape · Small",
            detail: "Hunyuan3D 2mini · 0.6B · ~5 s per shape",
            repo: "zimengxiong/hunyuan3d-mlx-shape-small",
            revision: "b7536809d38ad13fe6a9b7769a41fd5d42e520df",
            files: [
                CatalogFile(path: "config.yaml", bytes: 1_628,
                            sha256: "cabcba7f6115752c8fe5b370e12bf714936f70377a8a80f151872f76c2d64609"),
                CatalogFile(path: "model.fp16.safetensors", bytes: 3_819_958_234,
                            sha256: "3cc66f3bea33e4062b7dbc875ffe1d70c4888914aec3e91b60f94e9bd01b522b"),
            ]),
        CatalogModel(
            id: .shapeLarge,
            displayName: "Shape · Large",
            detail: "Hunyuan3D 2.0 turbo · 1.1B distilled · ~17 s per shape",
            repo: "zimengxiong/hunyuan3d-mlx-shape-large",
            revision: "5ad04593521ff80875ac007ef8185209368f18bc",
            files: [
                CatalogFile(path: "config.yaml", bytes: 1_663,
                            sha256: "4712421fe32d57c678be3be2b608acdb8871985f0b81646a883d136abc63feb7"),
                CatalogFile(path: "model.fp16.safetensors", bytes: 4_930_777_530,
                            sha256: "5ee5a81e4df08a1c65b79910bf5b145a90376e526794f4607a4d5d068d62f269"),
            ]),

    ]

    static var all: [CatalogModel] { records }

    static func model(_ id: ModelID) -> CatalogModel {
        records.first { $0.id == id }!
    }

    // MARK: onboarding bundles (§4.2)

    /// Fast start: small pair (~7.7 GB).
    static let fastStart: Set<ModelID> = [.shapeSmall]
    /// Best quality: large pair (~13.6 GB).
    static let bestQuality: Set<ModelID> = [.shapeLarge]
    /// Everything (~21.3 GB).
    static let everything: Set<ModelID> = [.shapeSmall, .shapeLarge, .shapeMultiview]

    static func totalBytes(of models: Set<ModelID>) -> Int64 {
        models.reduce(0) { $0 + model($1).totalBytes }
    }
}
