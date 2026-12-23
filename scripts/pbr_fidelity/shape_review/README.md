# Isolated Shape → PBR review runner

Build with `bash scripts/pbr_fidelity/shape_review/build.sh /absolute/new/build-dir`.
The script compiles current Paint sources and the runner, reusing existing dependency
objects. It does not build/install the application. The executable invokes the
checkout's app_worker.py at its compile-time absolute location, using the installed
PBR Python runtime. Keep that checkout in place.

`shape-review request.json /absolute/new/run-dir` runs actual diffusion. Example
request (all input and executable paths are absolute):

    {"shape":"/data/shape.mesh","faceLimit":10000,"seed":"42",
     "references":{"front":"/data/front.png","left":"/data/left.png",
                   "back":"/data/back.png","right":"/data/right.png"}}

Supply top and bottom independently when real photos exist. Optional fields:
denseMesh (.mesh), preservedUV (float32 UV sidecar on an unmodified .mesh),
projectReferences (default false), reviewer (trusted executable). Shape GLB input
supports the simple geometry-only Modelr Shape format, not a general glTF scene.
The preset is 512 / 10 steps / 2048 / no superresolution / PBR surface repair.
This invokes the production pipeline, not the GUI, reducer or ProjectStore.

The reviewer is invoked synchronously as
`REVIEWER RUN/parent RUN/reviewed-albedo.f32`. parent contains the exact float32
albedo/MR before quantization, PNGs, a .tmesh with final normals, checkpoint.glb,
and snapshot.json with size, layout, hashes. Repair-stage caches (including the
legacy repair-only mesh with different normals) are one directory above. Exit 0
without an output to abstain; otherwise write little-endian float32 HWC RGB,
top-left, exactly size²×3 finite samples in [0,1]. A bad status, invalid file or
modified parent fails the run. Only result/result.glb marks a finished output.
No files in project history are read as outputs or replaced.

`shape-review --self-test /absolute/new/test-dir [ABS_REVIEWER]` exercises only
the export / response path with a 2×2 material, no weights or diffusion.

## Optional atlas-conditioned decoder proposer

Set the request's reviewer to the absolute path of `decoder-proposer`. Export
`REVIEW_DECODER` (the review-steps-capable Swift executable) and
`NATIVE_REVIEW_CAMERAS` (the corresponding registration executable); optionally
`REVIEW_STEPS=1..10` and `PBR_WEIGHTS`. To reuse a previously generated native
512 registration for this exact parent/request, set `REGISTERED_CAMERAS`.
`decoder-proposer --prepare-only PARENT CAMERAS NEW_WORK` only prepares on CPU.

The callback decodes a six-view warm start from the parent albedo *and MR*,
conditioned by the actual four to six registered photographs. Its UV offer is
the weighted visible diffusion-minus-codec RGB difference added **once** to the
exact float parent, not the full VAE reconstruction. No donor extrapolation, MR
replacement, view duplication, or coordinates chosen from test images. Artifacts:
`RUN/decoder-material-proposal/{capsule,prior,decoder,proposal-albedo.f32,proposal-atlas.json}`.
It is a proposer, not a validator. By default the callback leaves the actual Paint
result unchanged. To review a proposal, explicitly set `PBR_REGIONAL_GATE` to a
trusted executable accepting `PARENT_DIR OFFER_F32 FINAL_OUTPUT_F32`: it must
render and compare the true recomposed material and may abstain by writing
nothing. Do not copy the full offer as an unconditional gate.

Current bounds: 512px six-camera/full-mesh generation, no dense registration;
only positive-weight bake observations contribute. The weighting can smooth details
or average conflicting views. No guarantee of improvement or unseen-surface repair.
In current builds the generation frame returns before review. The parent maps
are evaluated synchronously, pipeline-owned model caches are evicted and unused
MLX buffers released before the callback. Paint without a reviewer keeps its
normal resident models. A subsequent reviewed Paint may need to reload weights.
Host snapshot arrays, the parent material, Metal runtime and subprocess overhead
still consume memory: the handoff does not guarantee that any decoder fits.
Measure real process footprints before and during a live trial; old binaries do
not include this change. For
offline trials use a disposable copy of the complete job (including registrations)
after Paint exits, not a modified approved parent. The cooperation lock applies
to review decoders, not to Shape or the app.

Current shape-review builds write `pre-review-memory.json` immediately before
executing an external callback (after checkpoint export and another allocator
cache clear). Active/cached/peak counters are MLX bytes in the parent only, not
RSS, wired memory, or the child's footprint. No memory ceiling is asserted.

## Bounded iterative callback (experimental)

Set request.reviewer to the absolute path of `iterative-review`. The usual
`REVIEW_DECODER`, `REVIEW_STEPS`, `NATIVE_REVIEW_CAMERAS` and `PBR_WEIGHTS` apply.
The fork includes an opt-in [physical regional gate](physical_gate/README.md). Set
`PBR_REGIONAL_GATE` to its absolute executable path and
`PBR_REVIEW_ROUNDS=2` (range 1–8). For an **offline disposable copy** of a
complete Shape run the equivalent invocation is:

    env PBR_REVIEW_ROUNDS=2 PBR_REGIONAL_GATE="$PWD/physical_gate/physical-gate" \
        NATIVE_REVIEW_CAMERAS=/absolute/native-review-cameras \
        REVIEW_DECODER=/absolute/review-decoder REVIEW_STEPS=1 \
        ./iterative-review /private/run/parent /private/run/reviewed-albedo.f32

Do not start this command during other inference. Each round calls decoder-proposer
with its own copy of the input checkpoint and Shape caches; registrations are
regenerated against that exact parent with the same real guide paths and seed.
Budget disk space for per-round caches, model outputs and physical renders.

The coordinator **does not select regions or compute a new score**. It accepts
only the existing gate protocol: `revision-ia-regional/decision.json` must attest
`aplicar_solo_albedo` and identify the parent and reimported compound by SHA-256;
`fisico.json`, `compuesto.glb`, `compuesto.png` and float output must agree.
The new checkpoint retains the actual GLB and PNG that were checked. It verifies
that the gate only appended a replacement base-colour image, all other GLB data
and metadata are preserved, and all untouched float texels remain exact.
Other GLB writer/decision protocols conservatively abstain. RGB8 identity stops
the chain; a byte change is **not** by itself evidence of perceptual gain.

An abstention, missing evidence or invalid proposal ends the loop with the last
accepted parent. If nothing passed, no final callback output is written. Without
a gate the callback abstains before decoding. `iterative-decoder-review/chain.json`
records what happened; each approved snapshot remains in its round directory.
The final material still needs independent comparison with the initial baseline
and held-out views. No project history, reference guides or approved assets are
modified.

For a controlled **experimental** review, set `PBR_REGISTERED_ATTENTION=1` to
build a sparse surface-reference plan from that round's actual cameras. An optional
`PBR_APPEARANCE_ANCHOR` must be a supplied view; the default is front. Use a decoder
built from the matching sources with both flags supported. Up to four reference
tokens per query may influence the albedo reference-attention block; occluded or
unsupported queries retain its global result. The bake still discards decoder MR.
The callback checks the decoder's reported guide order and active query counts.
These settings do not turn on the reviewer in the app or constitute acceptance.

**Physical latent feedback** (experimental; disabled): additionally set
`PBR_PHYSICAL_FEEDBACK=1` on the decoder proposer. It freshly registers
512px native views, fits lamps to distributed unedited UV anchors, and
reimports the current parent and anchored -12/+12 RGB8 perturbations under
those same lights. This is a joint RGB finite difference, **not** a full
colour-channel Jacobian. Clips, weak/nonlinear responses, silhouette boundaries,
depth, normal, face-owner mismatches and disagreement between registered
photographs veto an observation. Repeated source pixels do not count as two
photographs. Contradicted side labels are not swapped or used as witnesses.
Six target arrays are generated, but only real supplied guides can vote.
Feedback is a bounded residual for the decoder's current-parent latent; it is
not an albedo replacement or evidence of improved final material.

For preparation only (no weights or decoder), from this directory run
`"$PBR_PYTHON" decoder_proposer.py --physical-feedback-only PARENT REGISTERED_512 NEW_WORK`
with `NATIVE_REVIEW_CAMERAS` and `BLENDER` configured. Requires a native Shape
job including its mesh and six view caches. On success
`NEW_WORK/physical-observations/feedback/plan.json` binds payloads, guide
images, controls, prior albedo/MR and light fit. On insufficient evidence an
abstention report is written and no decoder is launched. The callback rejects
missing or unexpected per-step feedback receipts; if no latent update was
accepted it produces no proposal. UV anchor floats are unchanged in the
proposed atlas. No approval or default application behavior is changed.

Experimental `PBR_CHECKPOINT_APPEARANCE=1` uses the shipped DINO processor
(white RGB, 256 then 224 central crop; 16×16 patches + class token) and applies
the learned image projector to zero hidden states in the unconditional branch.
Only for verified 512px review capsules. No change to production defaults or to
the UV/MR acceptance rules. See `review_decoder/checkpoint_oracle` for the
independent Hugging Face / PyTorch CPU comparison. A matched preprocessing
contract alone does not demonstrate improved textures.
Every iterative native callback requires a single final independent reserve
before it releases an RGB atlas, including legacy appearance profiles. A zero
value for `PBR_FINAL_RESERVE` is rejected. Freeze the complete chain, compare the cumulative
material to the initial parent at 1024/1280/1536, using the first fit's lights.
On any adverse or unverified reserve, emit no atlas and preserve the original.
The reserve never feeds the proposer and never chooses another fraction.

`trajectory_anchor.after_handoff` transports only a *subsequent* pair of
decoded predictions onto an accepted UV checkpoint. It checks the exact
previous edited indices and preserves the previous float material outside the
new writable mask. `shared_learned_pigment.common_delta` is a separate
diagnostic proposal: it extracts a common RGB displacement from two to six
already-corresponded model predictions. Agreement among generated images is
not photographic evidence and neither operator approves edits.
