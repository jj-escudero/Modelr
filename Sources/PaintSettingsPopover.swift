import SwiftUI

/// The two texture-only engines share the validated fixed resolution and UV bake.
struct PaintSettingsPopover: View {
    @Environment(ProjectStore.self) private var store
    let projectID: Project.ID

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let project = store.project(projectID) {
                Text("Paint engine").fontWeight(.semibold)
                Picker("Paint engine", selection: modelBinding) {
                    ForEach(PaintModel.allCases) { m in Text(m.label).tag(m) }
                }
                .pickerStyle(.segmented).labelsHidden()
                Text(project.paintModel.detail + " · local Metal · 1024 / 2048 PBR")
                    .font(.caption).foregroundStyle(.secondary)
                Text("Uses four authentic cardinal references, plus top and bottom when available. Visibility is automatic. Every Paint creates a new UV atlas and textures from the original Shape. Geometry and previous versions are preserved.")
                    .font(.caption2).foregroundStyle(.secondary)
                seedRow(project)
            }
        }
        .padding(16).frame(width: 350)
    }

    /// Paint seed (§3: every paint version records its seed; pin to reproduce). The
    /// library now takes the initial-noise seed, so texturing is reproducible too.
    private func seedRow(_ p: Project) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Seed").fontWeight(.semibold)
                Spacer()
                if let last = lastRecordedSeed(p), p.paintSeed != last {
                    Button { store.setPaintSeed(last, for: projectID) } label: {
                        Image(systemName: "pin")
                    }
                    .buttonStyle(.borderless)
                    .help("Reuse the last paint run's seed (\(last))")
                }
                if p.paintSeed != nil {
                    Button { store.setPaintSeed(nil, for: projectID) } label: {
                        Image(systemName: "dice")
                    }
                    .buttonStyle(.borderless)
                    .help("Back to a random seed per run")
                }
                TextField("Random", text: seedBinding)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 120)
                    .multilineTextAlignment(.trailing)
                    .font(.callout.monospacedDigit())
            }
            Text("Empty = new random seed each run (recorded per version)")
                .font(.caption).foregroundStyle(.tertiary)
        }
    }

    /// The seed the newest paint generation actually ran with, if any.
    private func lastRecordedSeed(_ p: Project) -> UInt64? {
        p.generations.last(where: { $0.kind == .paint && $0.paintSeedRaw != nil })?.paintSeedRaw
    }

    private var modelBinding: Binding<PaintModel> {
        Binding(get: { store.project(projectID)?.paintModel ?? .trellis },
                set: { store.setPaintModel($0, for: projectID) })
    }

    private var seedBinding: Binding<String> {
        Binding(get: { store.project(projectID)?.paintSeed.map(String.init) ?? "" },
                set: { text in
                    let trimmed = text.trimmingCharacters(in: .whitespaces)
                    store.setPaintSeed(trimmed.isEmpty ? nil : UInt64(trimmed), for: projectID)
                })
    }
}
