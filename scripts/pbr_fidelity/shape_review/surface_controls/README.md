Usage: `surface-controls PARENT_DIR PLAN.json NEW_DIR`. The six `camaras` rows
are [elevation, azimuth] in degrees. Optionally add both `centro: [x,y,z]`
(renderer-normalized world coordinates after Shape axis conversion) and positive
`ancho` (orthographic full width in those units). Each view looks at the same
world point. The zoom changes clip XY only: (XY − projectedCenterNDC × W) ×
1.2/ancho. It does not rescale depth, normals or world position controls.

Slot labels are decoder control slots, not reference photograph identities.
Files use row-major little endian. In both modes: UV [512,512,2], one-based
visible face [512,512] (0 background), normal/position [512,512,3] and projected
basis [4,4] for origin, X, Y, Z in order. With zoom only: `-vertices-clip.f32`
[nv,4] and `-bary.f32` [512,512,3] in parent triangle vertex order. UV and
controls use precisely these fragments, not an upsampled full-mesh view.

`cpu_tests/main.swift` exercises the transform and interpolator with the CPU
backend and no model weights. Compile it alongside Crop.swift with the same
module/object flags as build.sh in place of the CLI main.swift.
