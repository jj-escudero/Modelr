# Checkpoint photograph conditioning: validation, not a release gate
The native review probe defaults to the existing appearance path. To isolate
differences with the original 2.1 appearance encoder, compare, on one frozen capsule:

| profile | input to DINO | unconditional DINO |
| --- | --- | --- |
| no flags | 518 / 1370 tokens | zero projected features |
| `--checkpoint-dino-input` | resize 256, center crop 224 / 257 tokens | unchanged |
| `--project-null-dino` | unchanged | projection of null hidden states |
| both flags | checkpoint-sized | projected null |

The upstream [appearance extractor](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/82920d643c0dc2f7bfd7255f45f62d386edfe60c/hy3dpaint/hunyuanpaintpbr/unet/modules.py)
uses the saved processor, not the native resolution of the positional table.
The [original classifier-free branch](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/82920d643c0dc2f7bfd7255f45f62d386edfe60c/hy3dpaint/hunyuanpaintpbr/pipeline.py)
zeros hidden states **before** the learned biased projector. These comparisons
do not assert equivalence of the complete sampler, number of steps, or the
multi-photo extension to upstream single-photo training.

`--checkpoint-layout-pair --review-steps 10` starts two trajectories from
one enrolled Gaussian sample, identical genuine references, material, controls
and schedule. It does not activate regional attention, directional DINO or
physical feedback. Never present an inference receipt as a material approval:
repack only albedo, reimport the actual single atlas and test the complete
physical and independent gates.

## Independent CPU oracle (no generation)
Use PyTorch 2.5.1, Transformers 4.46.0, safetensors, NumPy and Pillow in a
separate environment. Use the same frozen 512px RGBA review capsule as the
decoder. From the repository root, with the local MLX dependencies built:

~~~sh
probe=scripts/pbr_fidelity/review_decoder
"$probe/compile-probe.sh" "$NEW_ABSOLUTE_BUILD"
"$probe/checkpoint_oracle/check.sh" "$NEW_ABSOLUTE_BUILD" "$ORACLE_PYTHON" "$WEIGHTS" "$CAPSULE" "$NEW_OUTPUT" front
~~~

`check.sh` never writes the capsule or weights. It checks all supplied photos,
the actual 37×37 → 16×16 learned positional table and the null projection.
The final argument optionally checks all 40 layers on one supplied photograph:
the independent PyTorch process keeps one layer resident at a time; the Swift
comparison uses CPU. The output must be a new directory.
