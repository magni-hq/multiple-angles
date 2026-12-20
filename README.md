# multiple-angles-rtx-pro-6000

An inference engine for [fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA)
(on [Qwen/Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)) built for one
NVIDIA RTX PRO 6000 Blackwell (sm_120, 96 GB). Input: one image and a camera pose
(`<sks> [azimuth] [elevation] [distance]`, 96 poses). Output: the same subject from that viewpoint.

```python
from engine.api import Engine
eng = Engine("fast")   # "exact" | "quality" | "balanced" | "fast" | "fast-max" | "turbo" | "turbo-max"
img = eng.generate(pil_image, azimuth=90, elevation=30, distance=1.0, seed=0)
```

## Results: head-to-head on one RTX PRO 6000

Every row is measured by us on the same Modal `RTX-PRO-6000` (Server Edition, 600 W), same inputs, prompts and
seeds, 1024x1024, one request at a time, median end-to-end seconds per image after warm-up (compile / graph capture
excluded; every prompt length pre-warmed for compiled systems). 72-image set: 6 subjects x 12 poses covering all 8
azimuths, 4 elevations and 3 distances. Quality is measured against the stock BF16 diffusers output of the same preset:

* **pose agreement**: a VLM judge (Qwen3-VL-8B) says whether candidate and reference show the object from the same
  camera viewpoint (the thing this LoRA is for). Judge check: 97.2 % on an exact-math rerun, 95.8 % correct on
  different-pose pairs; +-1 image = +-1.4 points.
* LPIPS / DINO similarity to the reference image (sensitive to harmless per-seed detail changes).
* **visible defects**: a larger VLM judge (Qwen3-VL-32B) looks at each output alone for smeared, ghosted or broken
  parts, which the two measures above miss (see "Visible defects").

![speed vs quality, 72-image set](docs/frontier.png)

### fal preset: 28 steps, true CFG 4.5 (fal's hosted defaults)

| system | config | s / image | vs stock | pose agreement | LPIPS mean | DINO |
|---|---|---:|---:|---:|---:|---:|
| diffusers (stock) | BF16 | 36.71 | 1.00x | reference | 0 | 1 |
| diffusers + compile | BF16, cuDNN, regional compile (std set) | 30.64 | 1.20x | - | 0.019 | 0.993 |
| SGLang Diffusion 1.0.0 | best flags (std set) | 29.33 | 1.25x | - | 0.076 | 0.970 |
| vLLM-Omni 0.34.0 | best exact config | 28.69 | 1.28x | 97.2 % | 0.039 | 0.986 |
| **this engine, `exact`** | BF16, fused QKV + norm/RoPE kernel, GELU epilogue, 2D VAE | **27.70** | **1.33x** | 97.2 % | 0.036 | 0.986 |
| cache-dit 1.5.10 | BF16, DBCache + TaylorSeer + compile | 17.66 | 2.08x | 93.1 % | 0.045 | 0.979 |
| **this engine, `quality`** | BF16 + condition-image K/V reuse from step 13 + first-block step cache (threshold 0.14) | **13.12** | **2.80x** | 97.2 % | 0.045 | 0.981 |
| SGLang Diffusion 1.0.0 | + cache-dit | 11.98 | 3.06x | 86.1 % | 0.107 | 0.946 |
| vLLM-Omni 0.34.0 | + cache-dit (F1B0, rdt 0.24) | 11.85 | 3.10x | 97.2 % | 0.062 | 0.968 |
| **this engine, `balanced`** | BF16 steps 1-12, FP8 after, K/V reuse from step 13, step cache (threshold 0.20) | **9.09** | **4.04x** | 95.8 % | **0.049** | 0.967 |
| **this engine, `fast`** | 6 real steps, then 6 distilled jumps without CFG (FP8 + SageAttention 2, K/V reuse) | **7.44** | **4.93x** | 95.8 % | 0.062 | 0.973 |
| **this engine, `fast-max`** | 5 real steps, then 6 distilled jumps | **6.42** | **5.72x** | 91.7 % | 0.066 | 0.972 |

### Confirmation on unseen object types (144 images)

`fast` and `fast-max` use a LoRA we trained, and their step schedules were tuned on a 90-image held-out set. So they were
confirmed once on a third set that played no part in training or tuning: 48 objects from categories in neither the
training nor the benchmark sets (tractor, owl, grand piano, ...) x 3 poses. The rule was fixed beforehand: adopt only
if defects, LPIPS and pose are all not measurably worse than vLLM-Omni + cache-dit and than the previous `fast`.

| system | s / image | visible defects | pose agreement | LPIPS mean | DINO |
|---|---:|---:|---:|---:|---:|
| 28-step reference (`exact`) | - | 2.8 % | reference | 0 | 1 |
| vLLM-Omni 0.34.0 + cache-dit | 11.83 | 9.0 % | 94.4 % | 0.087 | 0.956 |
| previous `fast` (step cache, retired) | 8.52 | 10.4 % | 95.1 % | 0.084 | 0.956 |
| **`fast`** | **7.44** | 7.6 % | **97.9 %** | **0.065** | **0.973** |
| **`fast-max`** | **6.49** | 7.6 % | 95.1 % | 0.072 | 0.968 |

Paired differences against vLLM-Omni + cache-dit, with 95 % intervals (defects: mean judge probability):

| | LPIPS | visible defects | pose P(same) |
|---|---|---|---|
| `fast` | **-0.022 [-0.036, -0.011]** | -0.006 [-0.046, +0.032] | +0.020 [-0.015, +0.057] |
| `fast-max` | **-0.015 [-0.027, -0.006]** | -0.007 [-0.039, +0.026] | +0.002 [-0.031, +0.039] |

Both are measurably closer to the 28-step output, level on defects and pose, and 37 % / 45 % faster.

### Visible defects

Every accelerated 28-step system above, ours included, damages some images that the full 28-step run renders cleanly:
smeared thin parts, ghosted edges, broken patterns. On the confirmation set all four are measurably worse than the
reference (+0.05 to +0.07 mean defect probability). If that matters more than speed, use `exact`. Earlier versions of
this README called the previous `fast` "same quality" as vLLM-Omni + cache-dit from pose and LPIPS alone; defects had not
been tested. Tested since, the two are within noise of each other.

Flagged images on the 72-image set (1 image = 1.4 points): reference 0, vLLM-Omni exact 0, vLLM-Omni + cache-dit 4.2 %,
SGLang + cache-dit 4.2 %, cache-dit 2.8 %; ours: `exact`, `quality`, `balanced`, `fast`, `fast-max` 1.4 % each. All Lightning systems
tested, ours included, 0. The judge is a VLM: it agreed with a by-eye check on nearly all of the ~12 images compared.

### lightning4 preset: angles LoRA + 4-step Lightning LoRA, CFG off

| system | config | s / image | vs stock | pose agreement | LPIPS mean | DINO |
|---|---|---:|---:|---:|---:|---:|
| diffusers (stock) | BF16 | 2.90 | 1.00x | reference | 0 | 1 |
| diffusers + compile | BF16 (std set) | 2.42 | 1.20x | - | 0.014 | 0.995 |
| vLLM-Omni 0.34.0 | LoRAs pre-fused | 2.27 | 1.28x | 100 % | 0.031 | 0.988 |
| SGLang Diffusion 1.0.0 | best (std set; cannot set the Lightning scheduler) | 2.26 | - | - | 0.085 | 0.973 |
| cache-dit 1.5.10 | Lightning preset (std set) | 2.18 | 1.33x | - | 0.019 | 0.991 |
| diffusers + torchao FP8 | image-stream FP8 + compile | 1.87 | 1.55x | 98.6 % | 0.060 | 0.980 |
| **this engine, `turbo`** | step 1 BF16, then FP8 + SageAttention 2, condition-image K/V reuse in step 4, fused kernels, 2D VAE, static-shape text encoder | **1.47** | **1.97x** | 98.6 % | 0.037 | 0.984 |
| **this engine, `turbo-max`** | `turbo` + condition-image K/V reuse in steps 3-4 + FP8 MLPs in step 1 | **1.26** | **2.31x** | 100 % | 0.045 | 0.981 |

### Is the quality difference real? Paired comparisons on the same 72 images

Per-image differences (ours minus competitor) with 95 % bootstrap confidence intervals
(`scripts/paired_compare.py`). An interval containing 0 means no measurable difference at n = 72.

| ours vs competitor | speed | LPIPS diff [95 % CI] | pose P(same) diff [95 % CI] | reading |
|---|---|---|---|---|
| `exact` vs vLLM-Omni exact | 27.70 vs 28.69 s | -0.002 [-0.018, +0.013] | -0.007 [-0.059, +0.045] | same quality, 3.5 % faster |
| `quality` vs cache-dit | 13.12 vs 17.66 s | -0.001 [-0.010, +0.009] | +0.038 [-0.015, +0.095] | same quality, 26 % faster |
| `quality` vs vLLM-Omni + cache-dit | 13.12 vs 11.85 s | **-0.018 [-0.032, -0.004]** | -0.004 [-0.054, +0.044] | closer to the reference, 11 % slower |
| `balanced` vs cache-dit | 9.09 vs 17.66 s | +0.004 [-0.007, +0.013] | +0.025 [-0.011, +0.071] | same quality, 49 % faster |
| `balanced` vs vLLM-Omni + cache-dit | 9.09 vs 11.85 s | **-0.013 [-0.024, -0.006]** | -0.017 [-0.058, +0.025] | closer to the reference and 23 % faster |
| `fast` vs vLLM-Omni + cache-dit | 7.44 vs 11.85 s | -0.001 [-0.009, +0.009] | -0.013 [-0.055, +0.022] | no measurable difference, 37 % faster |
| `fast-max` vs vLLM-Omni + cache-dit | 6.42 vs 11.85 s | +0.003 [-0.009, +0.017] | -0.051 [-0.116, +0.005] | no measurable difference, but pose is borderline here (level on the other two sets), 46 % faster |
| `turbo` vs vLLM-Omni (lightning) | 1.47 vs 2.27 s | +0.006 [-0.000, +0.012] | -0.007 [-0.033, +0.012] | same quality (LPIPS interval borderline), 35 % faster |
| `turbo` vs torchao FP8 (lightning) | 1.47 vs 1.87 s | -0.024 [-0.040, -0.009] | +0.003 [-0.028, +0.040] | better LPIPS, same pose, 21 % faster |
| `turbo-max` vs torchao FP8 | 1.26 vs 1.87 s | -0.016 [-0.030, -0.005] | +0.015 [-0.009, +0.049] | better LPIPS, same pose, 33 % faster |
| `turbo-max` vs vLLM-Omni (lightning) | 1.26 vs 2.27 s | +0.014 [+0.008, +0.018] | +0.004 [-0.003, +0.013] | same pose, measurably lower LPIPS fidelity, 45 % faster: a speed option |

**Lightning vs 28 steps.** The 4-step Lightning preset itself (stock diffusers, BF16) shows the same camera viewpoint as
the 28-step fal-preset output on only ~75 % of images (ours 71 %, vLLM-Omni 74 %; within noise of each other). That
is not Lightning being wrong: judged against the *requested* azimuth by a larger VLM (Qwen3-VL-32B, which is itself
only ~50 % exact on this task), the Lightning output hits the requested azimuth as often as the 28-step output
(56 % vs 50 % exact, 74 % vs 71 % within 45 deg). Use a fal-preset mode when the output must match fal's hosted
28-step result; use `turbo` when the requested pose is what matters.

Rows marked "std set" were measured on the 24-image subset (first 4 poses); pose agreement is only computed on the
72-image set. Run-to-run quality noise is real: an earlier `balanced` config (threshold 0.16) measured LPIPS 0.050 /
pose 95.8 % before an exact VAE rewrite changed rounding, and 0.058 / 93.1 % after.

All rows, smaller sets, failed attempts and per-row JSON paths: [`docs/COMPETITORS.md`](docs/COMPETITORS.md),
[`CHANGELOG.md`](CHANGELOG.md). Hosted APIs publish 12-35 s per image for this model (WaveSpeed ~15 s,
SGLang's own B200 cookbook 35 s); we did not call hosted APIs.

## How it is fast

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

What did not work on this GPU (details in [`docs/DECISIONS.md`](docs/DECISIONS.md)): plain NVFP4 W4A4 (own
bit-exact kernels; 13 % per-layer error, washes images or flips poses), MXFP8 (30 % slower than row-wise FP8 in
cuBLAS), SageAttention 3 FP4 attention (cosine 0.93), SmoothQuant, BF16 end blocks, static step-skipping masks,
SageAttention in the composition step, a pure 7-step student, hybrids with 4 or fewer real steps (visible damage or
wrong poses), 20 instead of 28 steps, Inductor max-autotune, a compile cache on a network
volume, CFG batching (+2.5 % only), whole-transformer CUDA graphs (-0.8 %: already GPU-bound), FP8 MLPs in the
28-step composition phase.

## Modes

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
training. All other modes need only public weights. The step-cache `fast` (8.53 s) was retired on 2026-12-18.

## Serving

`modal_apps/serve.py` wraps `Engine` in a Modal class (one RTX PRO 6000 per container, `POST /generate`; not deployed
by default). Building a container from scratch takes ~4 min (model load, `torch.compile`, and a warm-up that runs every
encoded text length the 96-pose grammar produces, repeating rounds until no length is slower than 1.25x the best, so no
user request pays a recompile). The deployed class uses a Modal memory snapshot including GPU memory: once a container
has built and warmed the engine, later cold starts restore it instead: ready in 12-74 s (4 restores) instead of
262-324 s (5 full builds) (`modal_apps/snapshot_probe.py`; Modal created the snapshot within the first 2-3 cold starts
after each deploy). A restored engine produced bit-identical images to the container it was snapshotted from, and generation
speed is unchanged (first one or two requests up to 0.2 s slower). Measured through `serve.py` after warm-up, every
request: turbo 1.50 s, turbo-max 1.27 s, fast 7.46-7.48 s, fast-max 6.38-6.40 s; all 96 poses of the grammar through one warmed turbo
container (before K/V reuse): min 1.593 s, max 1.610 s (`modal run modal_apps/serve.py::grammar`). Compiled graphs are
specialised on image size: inputs are resized to ~1 MP keeping aspect, so warm the aspect ratios you expect with
`Engine(mode, warm_sizes=Engine.COMMON_SIZES)`; an unwarmed ratio compiles once on first use. Checked on landscape (1344x768) and
portrait (880x1184, which the pipeline makes 896x1184) inputs, 9 objects each, after warming both sizes: `fast` 7.46-7.64 s, `fast-max`
6.47-6.62 s, no shape-related damage next to `exact` (D-041).

## Layout

| path | what |
|---|---|
| `engine/api.py` | `Engine(mode)`: load, compile, pre-warm, `generate(image, azimuth, elevation, distance, seed)` |
| `engine/fast.py` | engine configuration: FP8 linears, per-step precision switch, caching, compile |
| `engine/processor.py` | fused-QKV attention processor, pluggable attention kernel |
| `engine/ckv.py` | transformer/block forwards with condition-image K/V reuse and the first-block step cache |
| `engine/kernels/joint_qkv.py` | fused QK-RMSNorm + RoPE + joint-concat Triton kernel (used by every mode) |
| `engine/kernels/nvfp4.py`, `mxfp8.py` | NVFP4 / MXFP8 quantization kernels for `torch._scaled_mm` (measured, not used by default) |
| `engine/ref.py` | stock diffusers reference pipeline (correctness oracle) |
| `bench/` | inputs, LPIPS/DINO gate, VLM pose-agreement, azimuth and visible-defect judges |
| `distill/` | training and confirmation subjects for the distilled LoRA |
| `scripts/` | `paired_compare.py` (bootstrap CIs), `plot_frontier.py` (chart) |
| `tests/` | CPU tests: pose grammar, kernel reference quantizers (`python -m pytest -q tests`) |
| `modal_apps/` | every GPU job (Modal `RTX-PRO-6000`), incl. competitor harnesses `comp_*.py` and `serve.py` |

## Running

```
modal run modal_apps/baseline.py::download            # weights into the HF cache volume
modal run modal_apps/baseline.py::inputs              # benchmark inputs
modal run modal_apps/serve.py::main --mode fast       # engine smoke: load, pre-warm, 4 timed requests
modal run modal_apps/baseline.py::main --preset fal --n-inputs 6 --n-poses 12 --tag x72   # BF16 reference -> fal_x72
modal run modal_apps/baseline.py::main --engine fast --preset hybrid-h4r64-step3000-h6j2.4.4.4.4.4 \
    --n-inputs 6 --n-poses 12 --tag x72_h6 \
    --fast-cfg fused=1,qkv_kernel=1,gelu_epi=1,vae_compile=1,vae2d=1,te_compile=1,te_static=1,late_attn=sage2,fp8_from_step=6,ckv=7 --ref-dir fal_x72   # = Engine("fast")
modal run modal_apps/judge.py::score --ref fal_x72 --cands fast_hybrid-h4r64-step3000-h6j2.4.4.4.4.4_x72_h6
modal run modal_apps/judge.py::defects --cands fast_hybrid-h4r64-step3000-h6j2.4.4.4.4.4_x72_h6
python scripts/paired_compare.py fast_hybrid-h4r64-step3000-h6j2.4.4.4.4.4_x72_h6 vllmomni_fal_cachedit_x72
```
