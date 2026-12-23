# modelr

native macos app for local image → 3d. both the shape and texture pipelines run in-process on [mlx swift](https://github.com/zimengxiong/hunyuan3d-swift) (no python, no pytorch, nothing leaves the machine) and render live in scenekit as they generate.

https://github.com/user-attachments/assets/555b455d-5e79-429d-8f7f-b768ad8bf8da

## models

modelr ships four models: one small and one large per stage. interested in integrating hunyuan3d into your app? checkout [hunyuan3d-swift](https://github.com/zimengxiong/hunyuan3d-swift)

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
- **Generate texture automatically** runs the selected Paint model immediately after a successful Shape commit. Configure Paint quality first; both model weights must be installed. Multiview Shape still uses four images. Paint, including automatic Paint, requires the four cardinal views (front, left, back, right). Top and bottom are optional independently; missing views are not substituted. Left and right refer to the **object’s** sides. Facing its front, move the camera to your right to photograph its left side, or to your left to photograph its right. Do not mirror the photos.
- **Paint references:** PBR conditions diffusion on all supplied views; atlas projection is independently configurable. Color Paint projects the supplied references. Supply transparent orthographic cutouts for projection. Top and bottom are texture-only and can be added after Shape. Keep the character’s front toward the bottom edge in both; the underside camera mirrors horizontal orientation relative to the top camera.
- **Bake from high-detail mesh**: new capped shapes keep the original dense mesh in history. Painting uses the dense surface for control images, with shared cameras and a visibility-aware view-space transfer to the simplified UV mesh; the export remains at or below its cap. Existing capped generations without a saved dense mesh need regeneration for this mode, but can still use reference projection. The options are enabled by default and can be disabled independently.
- The untextured and textured versions are saved separately. The viewport and version history show triangle counts; texture failure does not erase the committed shape.

## texture an existing mesh

Use **Import Mesh** in the project sidebar (OBJ or binary GLB). Modelr creates a texture-only project with an immutable original mesh and requires the same six orthographic references for Paint. Paint uses the selected RGB/PBR model and the same projection workflow; changing the input images and painting again creates a new version without regenerating or modifying the source. When projection is enabled use transparent cutouts (PBR can disable projection for ordinary opaque image conditioning).

In Paint settings, **Preserve original UVs** uses a usable 0–1 UV atlas as supplied (no xatlas re-unwrap); use a non-overlapping atlas. Otherwise Modelr creates new UVs. Imported meshes are not decimated unless **Limit triangles** is enabled; simplification uses new UVs and can bake from the original mesh. UVs, geometry and reference snapshots are versioned separately. Import currently supports static triangulated single-object/single-primitive GLBs (node transforms are baked into positions) and OBJ triangles/quads. Existing materials are replaced rather than edited; UV seam vertices can be split on OBJ import, normals are rebuilt, and rigged/animated/compressed or multi-object GLBs are rejected. Export with +Y up, +Z facing front.

## architecture!!

modelr is a simple app, but a lot of time went into designing a nice architecture for it, since generation, downloading, and painting take a lot of time, everything is designed to be responsive, including cancellations, no hung processes 😁. modelr is built around a single pure reducer: `reduce(state, event) -> (state', [Effect])`,
so the entire transition table (onboarding, downloads, shape, paint, cancel/fail edges,
stale-token protection) is unit-testable with no UI, network, or GPU. read
[`DESIGN.md`](DESIGN.md) for agents.

```
MainActor
  AppState (reducer + state)          Sources/Core/AppReducer.swift, AppState.swift,
    - AppPhase (onboarding/ready)                  AppEvent.swift, AppEffect.swift
    - ModelInstallStore [4 models]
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
                → Hy3DMLX          → HunyuanPaintMLX   (vendored in Packages/)
```

## misc
everything lives under `~/Library/Application Support/Modelr/`:

## install

modelr currently ships an apple-silicon build for macos 14 or later. download
[`Modelr.zip`](https://github.com/ZimengXiong/Modelr/releases/latest/download/Modelr.zip),
unzip it, and move `Modelr.app` to Applications. remove from quarentine:

```sh
xattr -dr com.apple.quarantine /Applications/Modelr.app
```

**Automatic pre-delivery texture check.** With *Project and validate references* enabled,
multiview and imported-mesh Paint runs align the available transparent cutouts and select
the most face-on visible photograph per texel. After baking and filling the atlas,
Paint renders the actual albedo from each reference camera (up to 768 px for the check).
It projects a bounded color correction and keeps it only if mean visible RGB error
improves without a material regression in any comparable view. This is a deterministic
check, not another diffusion run. It happens before the new textured version is saved.
Missing views are not evidence: an unseen sole can still require a better bottom
reference (rotate the working top/bottom image 180° if necessary).

**Experimental PBR diffusion guides.** In Paint settings, *Guide diffusion with all views*
enables up to six snapshotted guides in the **denoising** stage, independently of
*Project and validate references*. The reference UNet encodes the supplied views; the
denoiser attends to their combined appearance features. The front remains the global
DINO guide. There are no learned camera labels for these extra reference tokens: use
projection as well when precise placement matters. This switch is off by default,
doesn't change the geometry model and isn't needed to open older Paint versions.
Paint history shows the number of AI guides for new generations.


### Local PBR surface repair (Multiview)

For a source build, run `bash scripts/setup_pbr_runtime.sh` once. The PBR panel's
**Repair occlusions** switch is enabled by default; disable it for the original
paint path without the Python dependency. Color/RGB is unchanged. The PBR worker
runs locally, makes no downloads during paint, and modifies base color only.
Guide diffusion with all views, reference projection and dense bake remain
independent controls. For the settings used in the HD/orc comparison use
Balanced, all-view diffusion on, reference projection off and dense bake off.
