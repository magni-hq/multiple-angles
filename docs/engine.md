# How the engine works

Times and quality numbers are explained in [results.md](results.md).

* **Real steps first, distilled jumps after** (`fast`, `fast-max`). The first steps fix the composition and the pose, and a
  few-step student cannot learn them: the result is so sensitive to the noise that training averages over poses. So the
  real model runs those with CFG, and a rank-64 LoRA distilled from the fal preset covers the rest in jumps of up to 4
  steps without CFG: 18 (or 16) transformer forwards instead of 56. The LoRA is merged only into the FP8 weight copies,
  so the real steps stay untouched.
* **FP8 where it is safe, BF16 where it matters.** Pose (which side of the object faces the camera) is decided in
  the first denoising steps; FP8 there flips hard poses. `balanced` runs the first 12 of 28 steps in BF16 and the rest
  with FP8 linears; `fast` runs its 6 real steps in BF16 and its jumps in FP8; `turbo` runs the first of 4 Lightning steps in BF16. Both weight copies stay resident.
* **Fused attention prologue**: one Triton kernel does QK-RMSNorm, RoPE and the joint [text, image] concat for both
  streams (~0.3 ms/block less than the ~5 kernels it replaces); cuBLASLt tanh-GELU epilogue on BF16 MLP
  up-projections (~0.3 ms/block). Together: BF16 block 8.97 -> 8.32 ms.
* **FP8 linears**: per-token activation / per-channel weight E4M3 via `torch._scaled_mm` (cuBLAS, ~700 TFLOPS on
  sm_120), quantization fused into the producers by `torch.compile`.
* **SageAttention 2 (INT8 QK, FP8 PV)** built from source for sm_120: 1.68 ms vs 2.5 ms (cuDNN) per joint
  attention at 8.4k tokens; used only in FP8 steps.
* **Fused QKV** projections per stream, custom attention processor calling exactly one SDPA backend (cuDNN).
* **Condition-image K/V reuse** (`engine/ckv.py`): half of each forward's tokens are the input image's latents, which
  the model treats as a clean image and which change only through attention. Each block's condition K/V is recorded
  in the early full-sequence steps; later steps run only the noisy image and text tokens against it (an FP8 step at
  1 MP: ~370 -> ~170 ms). Without step caching on the fal preset it costs no measurable quality (LPIPS 0.041 vs 0.044).
* **Step caching**: a first-block residual cache (DBCache F1B0 semantics, own implementation so it composes with K/V
  reuse: cache-dit hooks the stock block forwards) skips the other 59 blocks when the first block's residual barely
  changed; separate per CFG branch, warm-up steps, at most 3 consecutive cached steps.
* **Exact 2D VAE**: the causal 3D (video) VAE on one frame reduces exactly to Conv2d on the last temporal kernel slice
  (encode 44 -> 17 ms, decode 70 -> 25 ms).
* **Compiled VAE and text encoder**, per-block `torch.compile`, every prompt length of the pose grammar pre-warmed,
  `gc.freeze()` after warm-up.

## What did not work

Details are in [`DECISIONS.md`](DECISIONS.md). On this GPU: plain NVFP4 W4A4 (own
bit-exact kernels; 13 % per-layer error, washes images or flips poses), MXFP8 (30 % slower than row-wise FP8 in
cuBLAS), SageAttention 3 FP4 attention (cosine 0.93), SmoothQuant, BF16 end blocks, static step-skipping masks,
SageAttention in the composition step, a pure 7-step student, hybrids with 4 or fewer real steps (visible damage or
wrong poses), 20 instead of 28 steps, Inductor max-autotune, a compile cache on a network
volume, CFG batching (+2.5 % only), whole-transformer CUDA graphs (-0.8 %: already GPU-bound), FP8 MLPs in the
28-step composition phase.

## Modes

The modes of the `fal` preset and of the `lightning4` preset are different settings, so compare times only within one preset.

| mode | preset | s / image (72-image median) | what it does |
|---|---|---:|---|
| `exact` | fal | 27.70 | BF16 math, same as stock diffusers up to kernel rounding |
| `quality` | fal | 13.12 | BF16 math; condition-image K/V reuse from step 13; step cache (threshold 0.14, warm-up 8) |
| `balanced` | fal | 9.09 | BF16 for steps 1-12, FP8 after; K/V reuse from step 13; step cache (threshold 0.20, warm-up 4) |
| `fast` | fal + distilled LoRA | 7.44 | 6 real steps with CFG (BF16), then 6 jumps without CFG (2, then 4 steps each; FP8 + SageAttention 2) |
| `fast-max` | fal + distilled LoRA | 6.42 | as `fast` with 5 real steps; first jump 3 steps |
| `turbo` | lightning4 | 1.47 | 4-step Lightning; step 1 BF16, then FP8 + SageAttention 2; condition-image K/V reuse in step 4 |
| `turbo-max` | lightning4 | 1.26 | `turbo` with K/V reuse from step 3 + FP8 MLPs in step 1 (trades some fidelity for speed) |

`fast` and `fast-max` load the distilled LoRA from `$ANGLES_DISTILL_DIR/h4r64/step3000` (default `/data/distill/ckpt`, the
Modal data volume). The weights are not published; `modal_apps/distill_data.py` and `distill_train.py` reproduce the
training. All other modes need only public weights. The step-cache `fast` (8.53 s) that this one replaced was retired on 2026-12-18.

## Layout

| path | what |
|---|---|
| `engine/api.py` | `Engine(mode)`: load, compile, pre-warm, `generate(image, azimuth, elevation, distance, seed)` |
| `engine/fast.py` | engine configuration: FP8 linears, per-step precision switch, caching, compile |
| `engine/processor.py` | fused-QKV attention processor, pluggable attention kernel |
| `engine/ckv.py` | transformer/block forwards with condition-image K/V reuse and the first-block step cache |
| `engine/kernels/joint_qkv.py` | fused QK-RMSNorm + RoPE + joint-concat Triton kernel (used by every mode except `balanced`) |
| `engine/kernels/nvfp4.py`, `mxfp8.py` | NVFP4 / MXFP8 quantization kernels for `torch._scaled_mm` (measured, not used by default) |
| `engine/ref.py` | stock diffusers reference pipeline (correctness oracle) |
| `bench/` | inputs, LPIPS/DINO gate, VLM pose-agreement, azimuth and visible-defect judges |
| `distill/` | training and confirmation subjects for the distilled LoRA |
| `scripts/` | `paired_compare.py` (bootstrap CIs), `plot_frontier.py` (chart) |
| `results/` | every raw run, one JSON file each |
| `tests/` | CPU tests: pose grammar, kernel reference quantizers (`python -m pytest -q tests`) |
| `modal_apps/` | every GPU job (Modal `RTX-PRO-6000`), incl. competitor harnesses `comp_*.py` and `serve.py` |
