# A real guide as the upright front camera
`expert_camera_frame.py` rotates the coordinate frame, not the photograph. Supply the real donor photo unchanged as the single front condition. No interpolated/virtual guide is created. The question of whether this helps the trained model remains empirical.

```python
from expert_camera_frame import frame, controls_to_front, to_front, from_front
P1,N1 = controls_to_front(P,N,donor,hit=hit)  # shape [6,H,H,3], encodings of renderControl
prior1 = to_front(prior_rgb,donor)            # RGB channels must NOT rotate as world vectors
answer = from_front(expert_rgb,donor)         # native view order and pixel layout
```

Frames and prior outputs are ordered F,L,B,R,T,D. For each canonical output slot the table specifies the original **source** slot and the required CCW array rotation (np.rot90, 0–3 quarter turns). No transpose as a reflection, no resampling; square grids only. Input views may have arbitrary trailing channels.

|donor|sources|turns|
|---|---|---|
|F|F L B R T D|0 0 0 0 0 0|
|L|L B R F T D|0 0 0 0 3 1|
|B|B R F L T D|0 0 0 0 2 2|
|R|R F L B T D|0 0 0 0 1 3|
|T|T L D R B F|0 1 0 3 2 2|
|D|D R T L B F|0 3 0 1 0 0|

Internal model coordinates are already post-MeshRender.loadMesh (NOT glTF axes). Let C_i be the rows (right,up,eye) of MeshRender.mvMatrix. The world rotation is R=C_frontᵀ C_donor; it maps column xyz as p'=R p for both position and normal. The encoded [0,1] channels permute, and a negative sign is 1−channel. Background is explicitly kept white; no normal renormalization. front source=donor with zero roll even at the poles, whose rolls are fixed by the native azimuth. `from_front` inverts the spatial stack only; it is intended for RGB/features, not for unrotating xyz channels.

`python -m unittest -v test_expert_camera_frame` exercises all 36 mappings with exact non-symmetric pixel lattices, proper rotations, inversion, vector encoding, and white backgrounds. `python expert_camera_frame.py JOB... --json NEW_FILE` checks source vs reoriented continuous projections and depths using actual positions in every foreground pixel of every view cache. **Do not conflate** error added by the frame conversion with the pre-existing residual between a stored world point, its raster pixel center, and its stored depth: the command discloses the latter separately under identity_cache_residual. It never uses a per-view calibration or image warp to force agreement.
