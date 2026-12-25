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

- **Limit triangles** is optional (off by default). Choose a preset or type a maximum between 100 and 2,000,000. Modelr simplifies the generated mesh before UV unwrapping; if the cap cannot be reached safely, the run fails rather than committing an over-budget mesh.
- **Generate texture automatically** runs the selected Paint model immediately after a successful Shape commit. Configure Paint quality first; both model weights must be installed. For Multiview, the four reference images generate the geometry, and the frontal image conditions diffusion. Paint can also project the four original views plus optional top and bottom views onto the final atlas.
- Texture references are automatic; the original engines retain reference projection. The experimental TRELLIS.2 engine blends per-view texture-flow velocities using real mesh visibility instead. Both bake onto the saved low-poly receiver, not an archived dense Shape.
- The untextured and textured versions are saved separately. The viewport and version history show triangle counts; texture failure does not erase the committed shape.

## texture an existing mesh

Use **Import Mesh** in the project sidebar (OBJ or binary GLB). Modelr creates a texture-only project with an immutable original mesh and supports one front reference plus up to five optional orthographic references. Paint uses the selected RGB/PBR model and the same projection workflow; changing the input images and painting again creates a new version without regenerating or modifying the source. Use transparent orthographic cutouts for reliable alignment. TRELLIS requires four cardinal views and uses six if both vertical views are supplied.

In Paint settings, **Preserve original UVs** uses a usable 0–1 UV atlas as supplied (no xatlas re-unwrap); use a non-overlapping atlas. Otherwise Modelr creates new UVs. Imported meshes are not decimated unless **Limit triangles** is enabled; simplification uses new UVs for the legacy engines. TRELLIS never simplifies a receiver and preserves available original UVs. UVs, geometry and reference snapshots are versioned separately. Import currently supports static triangulated single-object/single-primitive GLBs (node transforms are baked into positions) and OBJ triangles/quads. Existing materials are replaced rather than edited; UV seam vertices can be split on OBJ import, normals are rebuilt, and rigged/animated/compressed or multi-object GLBs are rejected. Export with +Y up, +Z facing front.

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
                → Hy3DMLX          → HunyuanPaintMLX or TRELLIS.2 native Metal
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

## Experimental TRELLIS.2 Paint (local validation)

Choose **TRELLIS.2** in Paint settings. In Settings → Models, use **Link verified GGUF folder…** to select a folder containing the four exact 1024 GGUF files listed in [the runtime notes](vendor/trellis2/INTEGRATION.md). Existing local weights are SHA-256 verified and linked rather than copied. No downloads or terminal are required to paint. The original Color and PBR engines remain available.

TRELLIS.2 uses front, left, back and right (plus top and bottom when both authentic references exist), native Metal, 12 steps, 1024 texture-field resolution, 2048 PBR atlas. The fixed Shape is encoded once; no Shape regeneration, dense bake, remeshing, or decimation. Selecting a previously painted version preserves its exact UV receiver provided it matches the Shape; a raw Shape without UVs gets one xatlas unwrap, with seam duplicates retaining corner positions and normals. Attach an optional matching tangent-space normal PNG using the normal-map menu on the painted viewport; GLB embeds it with the albedo and metallic-roughness textures.

The app can be built with `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer make build` (which prepares the pinned native runtime if missing). See [runtime and license notes](vendor/trellis2/INTEGRATION.md). This is an experimental local build, not a distributed model bundle.

**Legacy PBR diffusion guides:** the original PBR model retains its optional all-view denoising guides and occlusion repair, separate from TRELLIS.

### Local PBR surface repair (Multiview)

For a source build, run `bash scripts/setup_pbr_runtime.sh` once. The PBR panel's
**Repair occlusions** switch is enabled by default; disable it for the original
paint path without the Python dependency. Color/RGB is unchanged. The PBR worker
runs locally, makes no downloads during paint, and modifies base color only.
The legacy all-view diffusion guide setting remains independent of occlusion repair.
