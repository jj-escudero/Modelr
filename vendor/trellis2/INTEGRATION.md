# Modelr / TRELLIS.2 texture-only experimental runtime

## Runtime and dependency provenance (local Apple Silicon build)

- pwilkin/trellis.cpp v0.9.1, commit `6b9d57fb556641497e5b1e09a4b6b021e9c551c5`, MIT. GGML v0.24.0, submodule commit `f8697b33795db2ee6a2569b40853ca6aaa69f9b9`, MIT.
- The STEP 2 patch, geometric visibility header, preset UV bake driver and audited raster copy are carried here verbatim except the driver writes lossless PNG directly from the validated RGBA bytes (STB) rather than raw buffers. Test code is preserved; assertions enabled for visibility test. No Shape changes.
- Pinned checkout supplies bundled cgltf, stb, xatlas, meshoptimizer, fqms; license notices copied from sources. WebP, retopology matching/collision disabled; Metal embedded shaders + Accelerate/BLAS. CMake 4.5.1; Apple clang 21.0.0 (CLT); Xcode 27.3 (27C47) for Swift app, macOS 27.2.1 Apple M5 32 GiB. No external Python runtime for TRELLIS.
- Build: `scripts/build_trellis_runtime.sh` (source checkout into ignored `runtime/trellis-src`, CMake release build into `runtime/trellis-build`, tests and relocatable ad-hoc-signed helpers into `runtime/trellis`). Optional `TRELLIS_SOURCE` and `TRELLIS_GGML_SOURCE` designate *local Git repositories* holding the pinned commits; no workspace-specific path is embedded in the app. Make prepares runtime if missing. The native binaries and weights are not committed.
- XcodeGen copies this native folder into `Contents/Resources/trellis`. The app uses the resource URL and `@loader_path` dylibs, with no experimental script or Python subprocess. No model files in app. Ordinary termination/cancel terminates and reaps child; stage files are removed before the GPU arbiter grants another job.

## Weights — distinct from runtime

Verified GGUF conversions from `ilintar/trellis2-gguf`, revision `b351a711f70feb136c98297c501a69b28586e594` (not Microsoft-produced GGUF). Original TRELLIS.2-4B model card `microsoft/TRELLIS.2-4B`, revision `af44b45f2e35a493886929c6d786e563ec68364d`, MIT. DINOv3 ViT-L/16 mirror `timm/vit_large_patch16_dinov3.lvd1689m`, revision `30c1109559f65dea34316b0d4842d35c5771fe11`, **DINOv3 license** (not MIT); [original terms](https://ai.meta.com/resources/models-and-libraries/dinov3-license). Archived model-card metadata here and original research logs. GGUF conversion does not replace original model licenses. No redistribution of any weights.

| Filename | Bytes | SHA-256 |
|---|---:|---|
| shape_enc.gguf | 709034016 | 12537fb8dfb976a557d7b07cd4be3d058af6b9bdf9f89a363d01a771e50bb528 |
| dinov3.gguf | 606773440 | b2e84087aebeb06440da4f5970413153f7f27f71ede7bab993e82accd839d936 |
| tex_dec.gguf | 948713888 | 858d1e0079254e1d1f0596d7fa3a747d21bfe80f83d810e735a1e0b9db550322 |
| tex_flow_1024.gguf | 2586734336 | c0a51917c1e5a9dad4d8a49cdf47553e21fd47716d46e53c5f44fcc7bf7f3af1 |

Total 4,851,255,680 bytes, no quantized Q4/Q8 weights; only four required, no SS/shape flow/shape decoder/BiRefNet. The app installs links under `~/Library/Application Support/Modelr-Multiview/models/paint-trellis` after sizes + SHA-256 verification; remove deletes links, not originals. If source moved, link again via Models (remove existing slot or restart for disk detection). No direct download in this local-only build.

## Separate Shape model

Unchanged existing Shape Multiview pipeline (Hy3DMLX vendored Swift/MLX; Modelr base revision 81822fa4ee40ed9cceb6412a855b624ad024ee3f), checkpoint `tencent/Hunyuan3D-2mv` pinned `0876605`, config + FP16 safetensors verified by original ModelCatalog (4,928,151,562 bytes for weights, SHA256 d36f5881bcdc56726b73e517cd444c13c60732431622da7268145355c8d38e9c). Hunyuan3D weights are subject to Tencent's Hunyuan3D community/model license, separate from either runtime and DINOv3. No new Shape dependencies or weights. Original Color/PBR checkpoints and their licenses unchanged.

## Method and limitations

Input glTF +Y up, +Z front maps to latent +Z up, -Y front. Numeric directions: front 0°, Modelr left 90° (+X), back 180°, right 270° (-X); top 0°/+90°, bottom 0°/-90°. No synthetic captures, flips or per-object tweaks. Four cardinal guides required; both vertical guides are used if available. The retained preprocessing runs per-image, DINO global embeddings, shape-guided sparse visibility (90% incidence + BVH unoccluded, 10% radial; radial fallback). 12 steps at texture field 1024, 2048 atlas. This is a soft geometry prior, not a calibrated image reconstruction; physical roughness/metallic truth is not guaranteed. Transparent references recommended. Texture-only field dump is before any remesh; the preset baker checks exact triangle-corner correspondence then bakes UVs, failing on collapsed UV with positive 3D area, ignoring only zero-area physical/UV faces for raster iteration. No output geometry from TRELLIS. New Shape has no UVs: xatlas creates them once and duplicates seam vertices only; existing receiver is byte-preserved. New atlas indices necessarily differ from unwrapped Shape indices, with unchanged ordered source triangle corners and normals. Manual normal map is optional, not generated.

On 32 GiB M5, the approved earlier 6-view 1024 moto inference was ~23 min / ~5.35 GB process RSS (not VRAM); other assets vary. Progress reflects completed actual flow steps. No promise of speed or physical accuracy beyond local test. This build is for local validation only.
