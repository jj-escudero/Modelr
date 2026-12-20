Offline reproduction of the PBR occlusion trial. The app now uses the same correction functions via app_worker.py and an in-process MLX bake. Tested with the six
512px generated PBR albedo views, no super-resolution, and the same UV-mapped
export mesh used for controls and bake. Do not mix runs, atlas layouts or cameras.
Coordinates/depth are in Modelr normalized space. No garment, palette, shoulder
mask or screen coordinates are supplied. The fallback uses proximity and normal
similarity; it is not proof of material identity or topological connectivity on
thin or touching surfaces. Test on a second mesh before production.

With existing Debug build products and a Python environment containing numpy,
Pillow and scipy, build the helper to an absolute temporary directory:
`bash build.sh /tmp/pbr-occlusion-tool`. Run
`python run.py --helper /tmp/pbr-occlusion-tool/occlusion --mesh exported.tmesh --views run.views.png --base original-D.png --work /tmp/new-trial`.
The work directory must not already exist. candidate.png is a replacement base
color only. The six-camera order, UV convention and weighting match the PBR
bake. No prompt, mesh generation, material-map or original-file changes.
