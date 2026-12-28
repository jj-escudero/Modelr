# modelr

native macos app for local image → 3d. the original shape and paint pipelines run in-process on [mlx swift](https://github.com/zimengxiong/hunyuan3d-swift) (no python, no pytorch, nothing leaves the machine) and render live in scenekit as they generate.

https://github.com/user-attachments/assets/555b455d-5e79-429d-8f7f-b768ad8bf8da

## models

modelr retains the original small and large checkpoints per stage and adds Shape Multiview and experimental TRELLIS.2 Paint. interested in integrating hunyuan3d into your app? checkout [hunyuan3d-swift](https://github.com/zimengxiong/hunyuan3d-swift)

times below are measured in-app on an M4 Max (with mesh decimation before paint).

| slot | checkpoint | notes | time |
|---|---|---|---|
| shape · small | `hunyuan3d-dit-v2-mini` (0.6b) | fastest, low ram | ~52 s |
| shape · large | `hunyuan3d-dit-v2-0-turbo` (1.1b) | 8-step consistency | ~57 s |
| paint · small | `hunyuan3d-paint-v2-0` | rgb color, 2048 atlas | ~94 s |
| paint · large | `hunyuan3d-paintpbr-v2-1` | pbr (albedo + metallic-roughness), 4096 atlas | ~139 s |

## multiview fork · output settings

In the Shape settings popover:

- **Limit triangles** is optional (off by default). Choose a preset or type a maximum between 100 and 2,000,000. Modelr simplifies the generated mesh to the full requested budget before UV unwrapping (no additional 90% reduction or edge flips); if the cap cannot be reached safely, the run fails rather than committing an over-budget mesh.
- **Generate texture automatically** runs the selected Paint model immediately after a successful Shape commit. Configure Paint quality first; both model weights must be installed. For Multiview, the frontal and available authentic lateral/rear references generate the geometry. Auto Paint requires the four or six authentic references accepted by the selected TRELLIS engine.
- Both TRELLIS Paint engines blend per-view texture-flow velocities using real mesh visibility and bake onto the saved low-poly receiver, not an archived dense Shape. Editable quad export does not add a projection or a repaint.
- The untextured and textured versions are saved separately. The viewport and version history show triangle counts; texture failure does not erase the committed shape.

## texture an existing mesh

Use **Import Mesh** in the project sidebar (OBJ or binary GLB). Modelr creates a texture-only project with an immutable original mesh. Provide authentic front, left, back and right cutouts; top and bottom are used together when available. Paint creates a new version without regenerating or simplifying the source. Any original imported UVs remain archived; every Paint creates a fresh atlas from the immutable original mesh. Static triangulated single-object/single-primitive GLBs (node transforms baked into positions) and OBJ triangles/quads are supported; rigged/animated/compressed or multi-object GLBs are rejected. Export with +Y up, +Z facing front.

## editable quad export

Use the viewport Export menu → **USD · editable quads + texture maps** to save an ASCII USD (`.usda`) with actual three- and four-corner polygons. This is a separate, deterministic export view: the original Shape, saved Paint receiver, triangle count, and GLB export remain triangulated and unchanged. Quad grouping preserves the source diagonals, avoids UV seams, and leaves unsuitable triangles alone. It uses the original Shape connectivity only if the selected receiver has exact ordered position and normal correspondence; older or imported paintings fall back conservatively to their own connectivity.

For a painted USD, keep the companion albedo, metallic-roughness and optional normal PNGs beside it. The material uses USD Preview Surface (albedo sRGB, roughness G and metallic B in raw/linear MR). Open the USD in a DCC such as Blender (File → Import → Universal Scene Description); turn off subdivision if the importer offers it. Original triangulation provenance is stored in the USD custom attributes. A DCC may choose its own tessellation or compress custom normals; for the authoritative triangulated model, use the GLB. No new inference or repaint is performed when exporting quads.

## architecture!!

modelr is a simple app, but a lot of time went into designing a nice architecture for it, since generation, downloading, and painting take a lot of time, everything is designed to be responsive, including cancellations, no hung processes 😁. modelr is built around a single pure reducer: `reduce(state, event) -> (state', [Effect])`,
so the entire transition table (onboarding, downloads, shape, paint, cancel/fail edges,
stale-token protection) is unit-testable with no UI, network, or GPU. read
[`DESIGN.md`](DESIGN.md) for agents.

```
MainActor
  AppState (reducer + state)          Sources/Core/AppReducer.swift, AppState.swift,
    - AppPhase (onboarding/ready)                  AppEvent.swift, AppEffect.swift
    - ModelInstallStore [catalog models]
    - ProjectStore [shape/paint jobs, versions]    Sources/ProjectStore.swift
        │ effects
   ┌────┴─────────────┬───────────────────┐
   DownloadManager    EngineArbiter        (swiftui views = pure f(state))
   URLSession +       actor: exclusive     Sources/ContentView.swift,
   Range resume +     GPU owner, single    OnboardingView, ModelManagerView,
   sha256 verify      model residency      ProjectDetailView, MeshViewer, …
   (Core/)            (Core/)
                         │
                ┌────────┴────────┐
                ShapeEngine        PaintEngine        (serial, off-main)
                → Hy3DMLX          → TRELLIS.2 / SMD-TRELLIS.2 native Metal
```

## misc
project and model slots live under `~/Library/Application Support/Modelr-Multiview/`:

## install

modelr currently ships an apple-silicon build for macos 14 or later. download
[`Modelr.zip`](https://github.com/ZimengXiong/Modelr/releases/latest/download/Modelr.zip),
unzip it, and move `Modelr.app` to Applications. remove from quarentine:

```sh
xattr -dr com.apple.quarantine /Applications/Modelr.app
```

## TRELLIS Paint (local validation)

Paint has exactly two engines: **TRELLIS.2** (12 steps, original quality) and **SMD-TRELLIS.2** (4 distilled steps, faster; approved STEP5 candidate). Neither switches automatically. Both use native Metal, four or six authentic orthographic references, 1024 field / 2048 PBR atlas and the same visibility-guided bake. In Settings → Models choose **Import verified GGUF folder…** for each engine. TRELLIS.2 links the four verified files; SMD imports its separate student GGUF, sharing the verified auxiliary weights if TRELLIS.2 is already installed. No terminal or download is required at inference time. See [runtime and license notes](vendor/trellis2/INTEGRATION.md) for hashes and requirements.

Paint never simplifies or remeshes the source. Every Paint, including repainting a painted version, resolves its original Shape and generates a new xatlas UV receiver and field from scratch. Seam duplicates retain ordered corner positions and normals; existing Paint UVs, textures, normal maps and fields are never inputs. If the original Shape is missing the run fails explicitly. Attach an optional matching tangent-space normal PNG using the normal-map menu on the painted viewport; GLB embeds it with the albedo and metallic-roughness textures. Old Color/PBR generations remain viewable and exportable; their engines and quality controls are retired. Selecting a new Paint run defaults to TRELLIS.2 if a project had a retired engine. Existing Shape generation is unchanged.

Build locally with `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer make build`. This is a local validation build, not a distributed model bundle.
