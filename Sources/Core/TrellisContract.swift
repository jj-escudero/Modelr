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

    /// The only permitted geometric change is xatlas seam duplication.
    /// Compare each ordered triangle corner (including winding and normals),
    /// not an unordered geometric surface that could hide a changed normal.
    static func sameOrderedSurface(_ source: MeshExporter.MeshData, _ receiver: MeshExporter.MeshData) -> Bool {
        guard source.faceCount == receiver.faceCount,
              source.indices.count == receiver.indices.count else { return false }
        func valid(_ mesh: MeshExporter.MeshData) -> Bool {
            mesh.verts.count == mesh.vertCount * 3 && mesh.normals.count == mesh.vertCount * 3 &&
            mesh.indices.count == mesh.faceCount * 3 &&
            mesh.verts.allSatisfy(\.isFinite) && mesh.normals.allSatisfy(\.isFinite) &&
            mesh.indices.allSatisfy { Int($0) < mesh.vertCount }
        }
        guard valid(source), valid(receiver) else { return false }
        for (a, b) in zip(source.indices, receiver.indices) {
            for k in 0..<3 {
                let i = Int(a)*3+k, j = Int(b)*3+k
                if source.verts[i].bitPattern != receiver.verts[j].bitPattern ||
                    source.normals[i].bitPattern != receiver.normals[j].bitPattern { return false }
            }
        }
        return true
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
