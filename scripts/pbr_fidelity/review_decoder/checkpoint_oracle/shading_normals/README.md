# Compare conditioning normals with the material that Paint exports

This is a diagnostic, not another mesh-normal generator for the application.
Use the sealed **parent/mesh.tmesh**, whose directions match the NORMAL
accessor of parent/checkpoint.glb. The similarly named outer mesh.tmesh
in a review job is an observation mesh: it can have the same topology,
positions and UVs but different vertex directions.

From the fork root:

```sh
bash scripts/pbr_fidelity/review_decoder/checkpoint_oracle/shading_normals/build.sh /tmp/new-normal-probe /absolute/path/to/isolated/products
/tmp/new-normal-probe/geometry /path/to/parent/mesh.tmesh /tmp/new-normal-images
```

The two output paths must not exist already. For each of the six production
cameras, *-original.f32 is the renderer control, *-position.f32 the unchanged
position control and *-exported.f32 the candidate conditioning map. Images
are 512×512 NHWC, little-endian float32 triples. Background is white. Do not
substitute the candidate unless the original raster, coverage and position
reproduce the native observation. A dense control mesh and a simplified output
are not necessarily interchangeable. The pixel operation is interpolation of
normalized vertex directions (not a second normalization at the fragment).

`control-vertices.f32` contains the renderer's directions transformed back
to the glTF frame, in the original vertex order. Pass `--vertices-only` as
the last argument to export just that file for a separate, disposable physical
reimport. Do not export such a changed mesh to the user. For a test of the
**model input**, keep the *actual* output normals, MR and geometry fixed.

The raster transforms positions as T(x,y,z)=(-x,z,-y) without changing the
winding; det(T)=-1. To express an authored direction in the same convention
as the raster's geometric cross products use det(T)T n = (x,-z,y). This is
a comparison of frames, not a proposal to flip every normal in a GLB.
