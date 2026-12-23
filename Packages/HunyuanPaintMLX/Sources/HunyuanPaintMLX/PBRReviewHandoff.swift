/// Generation must return only the parent material/geometry, never model or
/// conditioning objects. End this phase before possibly starting another decoder.
/// Kept free of MLX so residency and early-exit behavior can be tested without
/// either GPU work or heavyweight model fixtures.
enum PBRReviewHandoff {
    static func prepare<Parent>(forReviewer: Bool, generate: () throws -> Parent?,
                                materialize: (Parent) -> Void, dropResidents: () -> Void,
                                releaseUnusedBuffers: () -> Void) rethrows -> Parent? {
        guard let parent = try generate() else { return nil }
        if forReviewer {
            materialize(parent)  // synchronous: detach any lazy model graph first
            dropResidents()      // last long-lived references belong to the pipeline
            releaseUnusedBuffers()
        }
        return parent
    }
}
