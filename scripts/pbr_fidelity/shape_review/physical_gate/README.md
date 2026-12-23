# Physical PBR regional gate (experimental)

Use the executable in this directory as `PBR_REGIONAL_GATE`. Contract:
`physical-gate PARENT_DIR OFFER_F32 NEW_OUTPUT_F32`. Paths can be absolute or
relative to the caller. The parent must belong to a fresh disposable Shape run,
with the native runner's snapshot, request/run receipts, mesh.tmesh and six
viewN.bin files. The offer must have its decoder-material-proposal JSON receipt.
No project index, study directory, exemplar, ROI or previous job is consulted.

Required runtime:
- Python 3.11+ with NumPy, Pillow and SciPy. Set PBR_PYTHON to the executable
  or use the installed Modelr PBR Python.
- NATIVE_REVIEW_CAMERAS: current camera exporter, which supports the native
  target mesh only (not dense registration).
- BLENDER (alternatively BLA): Blender executable, or blender on PATH.
  Pass an executable, not a command line. No worker downloads or installations.

The gate preserves the former 2048-square physical-review policy, including
distributed unaffected anchors, native/alternate lamps and a second spatial
resolution. Fits are made against real photographs; four cardinal views are
required, top/bottom may each be absent. Colour and detail regressions can veto
a proposal. Surviving edits are packed into a new GLB with only its albedo
image replaced; the real recomposed material must pass rendered checks.

The Blender script receives its source GLB, job, registered camera directory,
resolution (512/768), explicit view keys, mode and frozen lights as arguments.
All output views use the original Paint camera extent; 768 means denser
sampling, **not** a crop. It fits the camera transforms to the job's actual
512-square geometry/depth controls as before. No source-code substitutions or
historical lamp files are used. Renderer and gate do not claim applicability
to arbitrary environments or shader types.

Diagnostic files live under JOB/revision-ia-regional (must not already exist).
Abstention creates decision.json without a callback output. A malformed input,
registration failure or failed renderer raises an error instead. An approved
output is a raw RGB float atlas with untouched texels retained exactly.

Verification:
- `python -B test_physical_gate.py`: unrelated-cwd import and no-render identity.
- `python -B replay_cpu.py ARCHIVED_JOB OFFER_F32 [APPROVED_F32]`: read-only
  numerical comparison against a complete prior execution. Uses temporary output,
  recomputes fits, ranks, attribution and decisions, checks every source GLB it
  would render and compares all compound artifacts. Substitutes recorded frames
  for Blender and the camera exporter. This is not a new end-to-end rendering test.

For **independent QA after freezing a compound**, run from the shape_review directory:
`"$PBR_PYTHON" -m physical_gate.audit_scales PARENT COMPOUND_GLB COMPOUND_PNG FROZEN_LIGHTS_JSON NEW_OUTPUT_DIR`.
It re-registers the real guides and reimports both GLBs at 1024, 1280 and 1536
without selecting texels or changing the light fit. Inspect every camera's gains,
losses and detail damage. A passing scale check alone is not model acceptance.

Final guard: every authenticated reference must be present in all three stages.
Both nominal sizes must have a wrong-to-right crossing; **any** correct-to-wrong
crossing or >3 colour/detail regression in any guide, including under the
shifted light, vetoes the compound. Gains under the shifted light are not
required (there is no new photograph under that lighting). The iterative
coordinator independently checks this report before accepting a new parent.

**Opt-in disjoint fallback**: set `PBR_DISJOINT_REVIEW=1` on the same
`physical-gate PARENT OFFER_F32 NEW_OUTPUT_F32` invocation. Without the flag the
existing predictor, costs and output contract are unchanged. Invalid provenance,
insufficient anchors, bad registration, or identity are not bypassed.

If the predictor has no supported trial, or its reimported compound fails,
the fallback uses actual nominal crossings at 512 and 768 to nominate visible
faces. From the six-slot mesh controls it projects only authentic requested
cameras, groups faces whose padded projections are disjoint in **every** guide,
and renders .25 and .5 doses for each group. Each face can elect a different
dose; the common physical policy also vetoes losses or colour/detail damage
under shifted light. Group results nominate only. The recomposed heterogeneous
union is rendered from a fresh GLB across all three stages. Material spill >1
RGB outside its padded boxes on comparable pixels vetoes that compound.

The first union passing those tests is frozen, then checked by
`physical_gate.audit_scales` at 1024, 1280 and 1536. The same guides are
registered independently on these pixel grids; these are **not new photographs**.
Any failure or error means no approved float file; a reserve rejection is final,
not a prompt to try another dose or group. Previously rejected predictor
artifacts become `prediccion-vetada*`; recomposed trials and local box evidence
remain in `disjoint-*`. Successful output contains only verified albedo changes.
This can require many CPU Blender renders and substantial scratch space. It
does not establish performance or visual generalisation on other models.

### Pixel centers and replay

New native camera manifests include `rasterConvention=swift-raster-endpoints-v1`.
SwiftRaster places the first and last NDC endpoints on integer image centers;
Blender’s orthographic width runs between *pixel edges*. Given a camera fitted
in the 512 control, the width in fit-pixel units is `n*511/(n-1)`, not 512.
Both match at 512. Render both parent and candidate using the same registration.
Unmarked historical camera caches replay their original 512-width frustum;
unknown marked conventions or mismatched sizes are rejected. This aligns rays;
it provides no independent evidence that a material improves.

For an isolated photo-registration experiment the native camera CLI additionally
accepts `--associated-alpha` after the size. It bilinearly interpolates associated
RGB and alpha, then returns straight RGB and the original coverage. Its manifest
records `photoSampling=associated-alpha-v1`; do not swap a reference bank under
a frozen fitter. This flag is independent of the endpoint geometry convention.

### Checks on the lighting explanation (offline)
A lamp fit can make a correct albedo look wrong. The optional
`chromatic_lighting` module compares a per-lamp linear RGB spectrum with
the neutral fit using *only* fixed geometric anchor samples. It never writes
texture pixels. `select_spectrum` retains neutral lighting unless the RGB
model wins on each held-out spatial group. A spectrum is not another guide
image. Proposals still require actual paired material renders, untouched
calibration anchors, distinct original photos, and independent reserve checks.
The ordinary calibration and sample counts are unchanged. Physical render
arrays must be finite even outside the silhouette (a detail filter can see
those neighbours); finite HDR values are valid.
