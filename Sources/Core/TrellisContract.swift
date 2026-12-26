import Foundation

/// Shared with the UI engine and headless tests; numeric angles deliberately
/// avoid trellis.cpp's textual left/right aliases.
enum TrellisContract {
    static let views: [(String, Int, Int)] = [
        ("front", 0, 0), ("left", 90, 0), ("back", 180, 0), ("right", 270, 0),
        ("top", 0, 90), ("bottom", 0, -90)
    ]

    static func imageArguments(_ references: [String: URL]) throws -> [String] {
        guard views.prefix(4).allSatisfy({ references[$0.0] != nil }),
              let front = references["front"] else {
            throw failure("Provide authentic front, left, back and right images.")
        }
        var args = ["--image", front.path]
        // Exactly four or six authentic views; never synthesize the missing
        // opposite vertical view.
        let selected = references["top"] != nil && references["bottom"] != nil ? views : Array(views.prefix(4))
        for (name, az, el) in selected.dropFirst() {
            if let url = references[name] { args += ["--view", "\(url.path):\(az):\(el)"] }
        }
        return args
    }

    /// Match triangle corner positions (including multiplicity) even when UV
    /// seams introduce duplicate vertex indices. Fail before expensive inference.
    static func sameSurface(_ source: MeshExporter.MeshData, _ receiver: MeshExporter.MeshData) -> Bool {
        guard source.faceCount == receiver.faceCount else { return false }
        func keys(_ mesh: MeshExporter.MeshData) -> [[UInt32]]? {
            guard mesh.verts.allSatisfy(\.isFinite),
                  mesh.indices.allSatisfy({ Int($0) < mesh.vertCount }) else { return nil }
            func corner(_ i: UInt32) -> [UInt32] {
                let j = Int(i) * 3
                return mesh.verts[j..<j+3].map { $0 == 0 ? 0 : $0.bitPattern }
            }
            return stride(from: 0, to: mesh.indices.count, by: 3).map { f in
                [corner(mesh.indices[f]), corner(mesh.indices[f+1]), corner(mesh.indices[f+2])]
                    .sorted { $0.lexicographicallyPrecedes($1) }.flatMap { $0 }
            }.sorted { $0.lexicographicallyPrecedes($1) }
        }
        guard let a = keys(source), let b = keys(receiver) else { return false }
        return a == b
    }

    static func progress(_ line: String) -> (Int, Int)? {
        guard line.contains("[flow]"), let bracket = line.lastIndex(of: "]") else { return nil }
        let parts = line[line.index(after: bracket)...].split(whereSeparator: \.isWhitespace)
        guard let pair = parts.first?.split(separator: "/"), pair.count == 2,
              let n = Int(pair[0]), let total = Int(pair[1]), total > 0, n >= 0, n <= total else { return nil }
        return (n, total)
    }

    static func failure(_ text: String) -> NSError {
        NSError(domain: "TRELLIS.2", code: 1, userInfo: [NSLocalizedDescriptionKey: text])
    }
}
