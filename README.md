# multiple-angles-rtx-pro-6000

An inference engine for [fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA)
(on [Qwen/Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)) built for one
NVIDIA RTX PRO 6000 Blackwell (sm_120, 96 GB). Input: one image and a camera pose
(`<sks> [azimuth] [elevation] [distance]`, 96 poses). Output: the same subject from that viewpoint.

```python
from engine.api import Engine
eng = Engine("fast")      # "exact" | "balanced" | "fast" | "turbo" | "turbo-max"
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

### fal preset: 28 steps, true CFG 4.5 (fal's hosted defaults)

| system | config | s / image | vs stock | pose agreement | LPIPS mean | DINO |
|---|---|---:|---:|---:|---:|---:|
| diffusers (stock) | BF16 | 36.71 | 1.00x | reference | 0 | 1 |
| diffusers + compile | BF16, cuDNN, regional compile (std set) | 30.64 | 1.20x | - | 0.019 | 0.993 |
| SGLang Diffusion 1.0.0 | best flags (std set) | 29.33 | 1.25x | - | 0.076 | 0.970 |
| vLLM-Omni 0.34.0 | best exact config | 28.69 | 1.28x | 97.2 % | 0.039 | 0.986 |
| **this engine, `exact`** | BF16, fused QKV + norm/RoPE kernel, GELU epilogue | **27.99** | **1.31x** | 97.2 % | 0.034 | 0.985 |
| cache-dit 1.5.10 | DBCache + TaylorSeer + compile | 17.66 | 2.08x | 93.1 % | 0.045 | 0.979 |
| **this engine, `balanced`** | BF16 steps 1-12, FP8 after, DBCache (rdt 0.16) | **13.71** | **2.68x** | 95.8 % | 0.050 | 0.970 |
| SGLang Diffusion 1.0.0 | + cache-dit | 11.98 | 3.06x | 86.1 % | 0.107 | 0.946 |
| vLLM-Omni 0.34.0 | + cache-dit (F1B0, rdt 0.24) | 11.85 | 3.10x | 97.2 % | 0.062 | 0.968 |
| **this engine, `fast`** | BF16 steps 1-12, FP8 after, same cache config as vLLM-Omni | **10.55** | **3.48x** | 97.2 % | 0.061 | 0.963 |

### lightning4 preset: angles LoRA + 4-step Lightning LoRA, CFG off

| system | config | s / image | vs stock | pose agreement | LPIPS mean | DINO |
|---|---|---:|---:|---:|---:|---:|
| diffusers (stock) | BF16 | 2.90 | 1.00x | reference | 0 | 1 |
| diffusers + compile | BF16 (std set) | 2.42 | 1.20x | - | 0.014 | 0.995 |
| vLLM-Omni 0.34.0 | LoRAs pre-fused | 2.27 | 1.28x | 100 % | 0.031 | 0.988 |
| SGLang Diffusion 1.0.0 | best (std set; cannot set the Lightning scheduler) | 2.26 | - | - | 0.085 | 0.973 |
| cache-dit 1.5.10 | Lightning preset (std set) | 2.18 | 1.33x | - | 0.019 | 0.991 |
| diffusers + torchao FP8 | image-stream FP8 + compile | 1.87 | 1.55x | 98.6 % | 0.060 | 0.980 |
| **this engine, `turbo`** | step 1 BF16, then FP8 + SageAttention 2, fused kernels | **1.67** | **1.74x** | 98.6 % | 0.037 | 0.985 |
| **this engine, `turbo-max`** | `turbo` + one cached step | **1.55** | **1.87x** | 97.2 % | 0.045 | 0.982 |

Rows marked "std set" were measured on the 24-image subset (first 4 poses); pose agreement is only computed on the
72-image set. Two exact-math systems (vLLM-Omni, ours) both score 97.2 %, and an earlier exact run of ours 94.4 %:
differences of a few points in that column are noise at n = 72.

All rows, smaller sets, failed attempts and per-row JSON paths: [`docs/COMPETITORS.md`](docs/COMPETITORS.md),
[`CHANGELOG.md`](CHANGELOG.md). Hosted APIs publish 12-35 s per image for this model (WaveSpeed ~15 s,
SGLang's own B200 cookbook 35 s); we did not call hosted APIs.

## How it is fast

* **FP8 where it is safe, BF16 where it matters.** Pose (which side of the object faces the camera) is decided in
  the first denoising steps; FP8 there flips hard poses. `balanced`/`fast` run the first 12 of 28 steps in BF16 and
  the rest with FP8 linears; `turbo` runs the first of 4 Lightning steps in BF16. Both weight copies stay resident.
* **Fused attention prologue**: one Triton kernel does QK-RMSNorm, RoPE and the joint [text, image] concat for both
  streams (~0.3 ms/block less than the ~5 kernels it replaces); cuBLASLt tanh-GELU epilogue on BF16 MLP
  up-projections (~0.3 ms/block). Together: BF16 block 8.97 -> 8.32 ms.
* **FP8 linears**: per-token activation / per-channel weight E4M3 via `torch._scaled_mm` (cuBLAS, ~700 TFLOPS on
  sm_120), quantization fused into the producers by `torch.compile`.
* **SageAttention 2 (INT8 QK, FP8 PV)** built from source for sm_120: 1.68 ms vs 2.5 ms (cuDNN) per joint
  attention at 8.4k tokens; used only in FP8 steps.
* **Fused QKV** projections per stream, custom attention processor calling exactly one SDPA backend (cuDNN).
* **Step caching** (cache-dit DBCache, first-block residual check, TaylorSeer) only after the BF16 phase.
* **Compiled VAE and text encoder**, per-block `torch.compile`, every prompt length of the pose grammar pre-warmed.

What did not work on this GPU (details in [`docs/DECISIONS.md`](docs/DECISIONS.md)): plain NVFP4 W4A4 (own
bit-exact kernels; 13 % per-layer error, washes images or flips poses), MXFP8 (30 % slower than row-wise FP8 in
cuBLAS), SageAttention 3 FP4 attention (cosine 0.93), SmoothQuant, BF16 end blocks.

## Layout

| path | what |
|---|---|
| `engine/api.py` | `Engine(mode)`: load, compile, pre-warm, `generate(image, azimuth, elevation, distance, seed)` |
| `engine/fast.py` | engine configuration: FP8 linears, per-step precision switch, caching, compile |
| `engine/processor.py` | fused-QKV attention processor, pluggable attention kernel |
| `engine/kernels/` | NVFP4 / MXFP8 quantization kernels (Triton) for `torch._scaled_mm` |
| `engine/ref.py` | stock diffusers reference pipeline (correctness oracle) |
| `bench/` | inputs, LPIPS/DINO gate, VLM pose judge |
| `modal_apps/` | every GPU job (Modal `RTX-PRO-6000`), incl. competitor harnesses `comp_*.py` and `serve.py` |

## Running

```
modal run modal_apps/baseline.py::download            # weights into the HF cache volume
modal run modal_apps/baseline.py::inputs              # benchmark inputs
modal run modal_apps/serve.py --mode fast             # engine smoke: load, pre-warm, 4 timed requests
modal run modal_apps/baseline.py::main --engine fast --preset fal --n-inputs 6 --n-poses 12 --tag x72 \
    --fast-cfg fused=1,fp8_from_step=12,cache=dbc,vae_compile=1 --ref-dir fal_x72
modal run modal_apps/judge.py::score --ref fal_x72 --cands fast_fal_x72
```
