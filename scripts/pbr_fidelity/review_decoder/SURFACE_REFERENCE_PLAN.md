# Optional regional reference attention

`review-decoder ... --appearance-anchor NAME --surface-reference-plan DIR`
uses a sparse correspondence plan for **conditional albedo reference attention**
only. No plan is used by default. The ordinary main/dual UNet paths and existing
global attention projections are shared, not reimplemented.

DIR/plan.json: schema 1; controls exactly front,left,back,right,top,bottom;
conditioningOrder exactly the anchor followed by the other supplied guides in
canonical order; grids [8,16,32,64]; k=4. For each g:
- {g}-indices.i32, {g}-weights.f32: little endian C-order [6*g*g,4].
- {g}-confidence.f32: little endian [6*g*g], finite in [0,1].
- Rows flatten control view, query row, query column. Indices address the actual
  concatenated cond sequence: the anchor has g² tokens, and each other guide
  has g² if g=8 or (g/2)² at the higher grids (2×2 pooling). Padding is (0,0).
- A positive confidence needs at least one positive finite prior weight.
  Multiply attention probability by its prior (log prior added before softmax),
  normalize per head over the four taps, using the existing albedo q/k/v and
  output projection. Mix with the learned global result by confidence. Zero
  confidence leaves the original global row intact; MR retains its global RA
  result. Active queries are evaluated in chunks of at most 128, never a dense
  new query × all-references mask. There are still ordinary global RA costs.

These are layer-level invariants, not evidence of final texture improvement or
bit-identical final MR. Later network layers can couple material streams. The
Shape review export contract independently keeps the original MR map unchanged.

Experimental `--surface-dino` also routes the **global appearance descriptor**
per generated camera, using genuine photographs only. At each of g=32 and 64
accumulate each source's confidence-weighted token mass over that camera. Both
scales must identify the same source with at least 1% of the grid area in mass
and >1.5× the runner-up. Otherwise retain the anchor. This is geometry-based:
an oblique control need not share its donor's name. The chosen guide's entire
DINO token sequence conditions that control's albedo stream, not a pixel copy.
MR's descriptor, unconditional CFG, diffusion seed and all reference attention
inputs stay unchanged. Subsequent coupling can change raw MR; it is not exported.
Default off. Callback opts in with PBR_REGISTERED_ATTENTION=1 and PBR_SURFACE_DINO=1.
