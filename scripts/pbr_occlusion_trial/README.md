Offline reproduction of the PBR occlusion trial. The app now uses the same correction functions via app_worker.py and an in-process MLX bake. Tested with the six
512px generated PBR albedo views, no super-resolution, and the same UV-mapped
export mesh used for controls and bake. Do not mix runs, atlas layouts or cameras.
Coordinates/depth are in Modelr normalized space. No garment, palette, shoulder
mask or screen coordinates are supplied. The standalone trial uses proximity and normal similarity, which do not prove material identity. In the app worker a separate material solver and native UV ownership restrict this fallback as described below.

With existing Debug build products and a Python environment containing numpy,
Pillow and scipy, build the helper to an absolute temporary directory:
`bash build.sh /tmp/pbr-occlusion-tool`. Run
`python run.py --helper /tmp/pbr-occlusion-tool/occlusion --mesh exported.tmesh --views run.views.png --base original-D.png --work /tmp/new-trial`.
The work directory must not already exist. candidate.png is a replacement base
color only. The six-camera order, UV convention and weighting match the PBR
bake. No prompt, mesh generation, material-map or original-file changes.


### Material and ownership in the app worker

* The reference palette is sampled once per distinct visible input. Re-encoding a guide or changing RGB under transparent pixels does not give it another vote. The normal view order and its random draws are preserved for distinct guides. This applies to the **hole solver**, not the diffusion model.
* When more than two triangles meet at a geometric edge, position alone cannot identify which sheet continues. The solver retains unambiguous two-incidence indexed pairs; otherwise it separates the branches at that edge. Ordinary two-face UV seams can still pass pigment.
* For each foreground texel in `index.bin`, `uv-owner.i32` carries the zero-based triangle chosen by the **same target UV rasterization** (little-endian signed 32-bit). On a multi-component mesh the changed witness that unlocks a spatial repair and its 80 color donors must be on the receiver's own component. An archived job without ownership cannot use this fallback across an unknown component; malformed ownership in a multi-component job is an error. The solver's accepted material colors are not discarded.
* This prevents transfer between disconnected sheets, not between different materials on a connected sheet. It does not certify unseen pigment, change the MR solver, or make the later edge pass an approval test.

Regression tests: `python -m unittest discover -s scripts/tests -p 'test_pbr*.py'` from the repository root with the worker's Python dependencies installed.
