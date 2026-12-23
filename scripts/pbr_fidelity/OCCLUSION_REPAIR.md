# Offline occlusion repair trial

**Scope:** replay a saved job; no inference, network access, GLB or app writes. Only RGB albedo is returned. The method is deliberately calibrated to **six decoder views of 512×512 and a 2048×2048 atlas**; it rejects unsupported formats rather than guessing how to rescale thresholds. Requires Python 3, NumPy, SciPy with cKDTree workers, Pillow.

    python3 occlusion_repair.py JOB CAMERA_DIR INPUT.png --dry-run
    python3 occlusion_repair.py JOB CAMERA_DIR INPUT.png --out NEW.png

Dry-run executes the actual transforms and prints JSON, including RGB SHA-256, number of candidates, accepted hole texels, seam status and actual changed-texel counts. Redirect stdout to save the report. Output must be a new path in an existing directory. All inputs are read-only; the seam pass abstains if either of its two optional inputs is missing, but malformed present inputs are not a supported fallback.

## Contract

* Supply geometry, observations, camera buffers, and albedo from the **same mesh, atlas layout, and aligned camera setup**. Byte-length/range checks cannot establish asset identity. Use the job's original coordinate system, centred and normalized, not arbitrary metres. The accepted maximum axis extent is 0.8–1.25, maximum absolute coordinate <0.7; scaling inputs to trick validation invalidates all neighbourhood thresholds.
* JOB: ordered unique signed little-endian 32-bit linear texel IDs in index.bin; 2048² bytes in coverage.bin; pos.bin, nrm.bin and obs0.bin through obs5.bin are little-endian float32 triples per ID. An observation contains image row, column, weight. Indices 0…5 use archived weights (1,.1,.5,.1,.05,.05) in front/left/back/right/top/bottom order. mesh.tmesh contains two uint32 counts, float32 position/normal/UV arrays, then uint32 triangle indices. Canonical texture UV is applied directly; do not flip V on export.
* CAMERA_DIR: exactly six .f32 binaries of shape (512,512,4), channels U, V, depth, validity. Filenames are immaterial; the filter takes the union of visible bilinear footprints plus one texel. These buffers must be distinct captures from the matching six cameras.
* INPUT.png: opaque 2048² RGB/RGBA PNG; prior albedo repairs are allowed. Optional JOB/decoder-color.png is a six-view 3072×512 horizontal PNG (not a UV atlas); JOB/bake0.png is the original 2048² baked albedo after inpaint. The seam pass requires both. Non-opaque inputs are rejected rather than silently dropping coverage.

## How to interpret a result

1. Only for holes: propose a local colour at existing apparent luma; accept only when the UV inpaint's initial EDT seed was on a different connected chart and far away in 3D, local covered neighbours on the target chart support the proposal and no original camera footprint would change. This is evidence, not proof: Navier–Stokes inpaint follows the seed stage and physically hidden details have no ground truth.
2. Separately, where exactly two views overlap, a weak grazing donor may abruptly disappear while another smooth view continues. Taper toward the continuing view only near that loss, where the base still agrees with original bake, neighbours' normals agree, and neither view shows a local edge. Not a global shadow lift. Changes directly covered texels in this second pass only.
3. No MR, geometry, normals, or neighbouring padding are edited. The hole pass protects canonical **level-0** bilinear samples, not all mip levels, anisotropic sampling or every oblique view. Seam reduction is partial. Candidate and changed counts differ because small corrections round back to original bytes. Compare unlit albedo and a neutral material/geometry control from multiple obliques before acceptance.

**Replay verification:** run dry-run first; run again with a fresh output; compare *decoded RGB* with the archived reference (PNG file encoders can vary). On the archived 06 reference the expected RGB-byte SHA-256 is c7472490b4a6c27c308ade99cd18f81cd3d133d6dbf089479b7513e88aeb4678; counts: 1,434 accepted hole, 1,774 actual seam, 3,208 total. Jobs without decoder samples should show visibility.status = abstained and totalChanged equal to acceptedHoleTexels.
