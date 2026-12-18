# Head-to-head on one RTX PRO 6000 (std set: 6 subjects x 4 poses, 1024x1024)

Protocol: `docs/BENCH_PROTOCOL.md`. Every row: same Modal GPU type, inputs, prompts, seeds; median end-to-end
seconds per image after warm-up. Quality gate vs the BF16 diffusers reference of the same preset
(`bench/quality.py`; noise floor of a pure kernel change: LPIPS 0.029, DINO 0.992; gate LPIPS <= 0.06, DINO >= 0.985).

## fal preset (28 steps, true CFG 4.5, angles LoRA 1.0)

| system | config | s / image | LPIPS mean | DINO | gate | result |
|---|---|---:|---:|---:|---|---|
| diffusers (reference) | stock BF16 | 36.96 | 0 | 1 | ref | `results/20261217-051957_ref_fal_RTXPRO6000_std.json` |
| vLLM-Omni 0.34.0 | stock (per-request LoRA, regional compile) | 31.90 | 0.039 | 0.989 | pass | `results/20261217-054533_vllmomni_fal_stock_RTXPRO6000_std.json` |
| vLLM-Omni 0.34.0 | best exact (LoRA pre-fused, CUDA graph) | 28.93 | 0.029 | 0.986 | pass | `results/20261217-060515_vllmomni_fal_best_RTXPRO6000_std.json` |
| vLLM-Omni 0.34.0 | + cache-dit (example defaults) | 11.81 | 0.056 | 0.973 | fail | `results/20261217-055749_vllmomni_fal_cachedit_RTXPRO6000_std.json` |
| vLLM-Omni 0.34.0 | + TeaCache 0.2 | 12.73 | 0.050 | 0.974 | fail | `results/20261217-055827_vllmomni_fal_teacache_RTXPRO6000_std.json` |
| diffusers + compile | BF16, cuDNN, `compile_repeated_blocks` max-autotune-no-cudagraphs | 30.64 | 0.019 | 0.993 | pass | `results/*_diffcompile_fal_RTXPRO6000_std.json` |
| diffusers + torchao FP8 | stock recipe (PerRow, all Linears) + compile: NaN in the text stream, black images | 21.53 | 0.805 | 0.037 | fail | `results/*_diffcompile_fp8_fal_RTXPRO6000_std.json` |
| diffusers + torchao FP8 | image-stream Linears only (repaired) + compile | 22.77 | 0.044 | 0.983 | fail | `results/*_diffcompile_fp8img_fal_RTXPRO6000_std.json` |
| **cache-dit 1.5.10** | DBCache F1B0 rdt 0.12 + TaylorSeer o1 + compile (13/28 steps cached) | **17.66** | 0.029 | 0.987 | pass | `results/*_cachedit_fal_RTXPRO6000_std.json` |
| Nunchaku 1.3.0.dev | community 2511 SVDQuant NVFP4 r128 (patched for zero_cond_t + Qwen LoRA) | 27.31 | 0.097 | 0.965 | fail (wrong views) | `results/*_nunchaku_fal_RTXPRO6000_std.json` |
| Nunchaku 1.3.0.dev | best_quality NVFP4 r256 | 28.64 | 0.081 | 0.968 | fail | `results/*_nunchaku_fal_RTXPRO6000_std_bq.json` |
| SGLang Diffusion 1.0.0 | stock (native backend, `/v1/images/edits`) | 30.38 | 0.067 | 0.969 | fail | `results/20261217-060519_sglang_fal_stock_RTXPRO6000_std.json` |
| SGLang Diffusion 1.0.0 | attention autotune (cuDNN) + performance-mode speed | 29.33 | 0.076 | 0.970 | fail | `results/20261217-062428_sglang_fal_best_RTXPRO6000_std.json` |
| SGLang Diffusion 1.0.0 | + cache-dit DBCache (its defaults, rdt 0.24) | 12.25 | 0.079 | 0.965 | fail | `results/20261217-061617_sglang_fal_cachedit_RTXPRO6000_std.json` |
| **ours** | fused QKV, FP8 linears, cuDNN, compile | 21.85 | 0.056 | 0.978 | fail (DINO) | `results/20261217-055411_fast_fal_RTXPRO6000_std_fused.json` |

## lightning4 preset (angles + Lightning 4-step LoRAs, CFG off)

| system | config | s / image | LPIPS mean | DINO | gate | result |
|---|---|---:|---:|---:|---|---|
| diffusers (reference) | stock BF16 | 2.86 | 0 | 1 | ref | `results/20261217-050605_ref_lightning4_RTXPRO6000_std.json` |
| vLLM-Omni 0.34.0 | LoRAs pre-fused | 2.26 | 0.017 | 0.991 | pass | `results/20261217-055428_vllmomni_lightning4_fused_RTXPRO6000_std.json` |
| vLLM-Omni 0.34.0 | + CUDA graph | 2.29 | 0.017 | 0.993 | pass | `results/20261217-055425_vllmomni_lightning4_best_RTXPRO6000_std.json` |
| diffusers + compile | BF16, cuDNN, regional compile | 2.42 | 0.014 | 0.995 | pass | `results/*_diffcompile_lightning4_RTXPRO6000_std.json` |
| diffusers + torchao FP8 | stock recipe: black images | 1.78 | 0.803 | 0.045 | fail | `results/*_diffcompile_fp8_lightning4_RTXPRO6000_std.json` |
| diffusers + torchao FP8 | image stream only (repaired) | 1.88 | 0.032 | 0.986 | pass | `results/*_diffcompile_fp8img_lightning4_RTXPRO6000_std.json` |
| cache-dit 1.5.10 | lightning preset F16B16 (1/4 steps cached) | 2.18 | 0.019 | 0.991 | pass | `results/*_cachedit_lightning4_RTXPRO6000_std.json` |
| Nunchaku 1.3.0.dev | NVFP4 + Lightning LoRA in the low-rank branch | 2.29 | 0.079 | 0.975 | fail | `results/*_nunchaku_lightning4_RTXPRO6000_std.json` |
| SGLang Diffusion 1.0.0 | stock | 2.51 | 0.086 | 0.973 | fail (scheduler) | `results/20261217-061136_sglang_lightning4_stock_RTXPRO6000_std.json` |
| SGLang Diffusion 1.0.0 | best flags, LoRAs merged | 2.26 | 0.085 | 0.973 | fail (scheduler) | `results/20261217-061134_sglang_lightning4_best_RTXPRO6000_std.json` |
| **ours** | fused QKV, FP8, Sage2 attention, compile | **1.72** | 0.029 | 0.987 | pass | `results/20261217-054610_fast_lightning4_RTXPRO6000_std_sage2.json` |

Notes: vLLM-Omni's FlashAttention-4 backend does not compile for sm_120 (CuTe error), FlashInfer attention needs
nvcc at runtime; its own merged-LoRA mode runs out of memory on 96 GB, so its best rows use a transformer with the
LoRA fused offline (same fusion as `engine/ref.py`). Its `diffusion_use_graph` CUDA-graph run varies by ~0.6 s
between containers.

Diffusers-ecosystem notes: torch 2.15 / diffusers 0.44.0.dev0 / torchao 0.18.0 / cache-dit 1.5.10; Nunchaku has no
wheel for torch 2.15 (ran on torch 2.12.1 + cu130) and no Qwen-Image-Edit-2511 support (zero_cond_t) or Qwen LoRA
path: both patched in `modal_apps/comp_diffusers_eco.py` (transformer cosine vs BF16+LoRA 0.9989 after patches).
Nunchaku's 4-bit GEMMs do not make it faster at 8.4k tokens (480 ms/forward: attention 32 %, W4A4 GEMMs 31 %,
~35 % unfused elementwise ops). Compiled systems were warmed with every timed pose (each text length).

SGLang notes: sglang 1.0.0 (`sglang[diffusion]`, torch 2.14.1+cu130), `sglang serve --model-type diffusion`, client
in-container on localhost. It silently ignores the fal LoRA (keys prefixed `transformer.` match 0 layers; `set_lora`
still returns 200): `comp_sglang.py` strips the prefix and aborts if a LoRA matches nothing. Its fal-preset output
differs systematically from diffusers (median LPIPS ~0.048 vs a 0.006 same-math floor; visible smear on chair_03).
Lightning rows fail because sglang 1.0.0 cannot set the Lightning scheduler (uses mu ~0.69 vs ln 3). torch.compile
in sglang recompiles per new prompt length (~170 s) and was slower in steady state; not used for "best".

## 72-image set (6 subjects x all 12 bench poses, incl. high-angle 60 deg, low-angle, close-up, wide)

Two quality measures vs the BF16 diffusers reference of the same preset:
* LPIPS / DINO (pixel/feature similarity; heavy per-seed tail even for exact math).
* **Pose agreement**: a VLM judge (Qwen3-VL-8B-Instruct, `bench/pose_judge.py`) answers whether reference and
  candidate show the object from the same camera viewpoint (P(yes) >= 0.5). Judge reliability on reference images:
  97.2 % "same" on an exact-math rerun (2/72, possibly genuine flips), 95.8 % "different" on different-pose pairs
  (`results/20261217-073324_judgecontrols_fal_x72.json`). With n = 72, +-1 image = +-1.4 points.

### fal preset

| system | config | s / image | pose agreement | LPIPS mean / median | DINO |
|---|---|---:|---:|---:|---:|
| diffusers (reference) | stock BF16 | 36.71 | ref | 0 | 1 |
| vLLM-Omni 0.34.0 | best exact (pre-fused LoRA, CUDA graph) | 28.69 | 97.2 % | 0.039 / 0.013 | 0.986 |
| cache-dit 1.5.10 | DBCache + TaylorSeer + compile | 17.66 | 93.1 % | 0.045 / 0.020 | 0.979 |
| vLLM-Omni 0.34.0 | + cache-dit (F1B0, warm-up 4, rdt 0.24, no TaylorSeer) | 11.85 | 97.2 % | 0.062 / 0.042 | 0.968 |
| SGLang Diffusion 1.0.0 | + cache-dit (its defaults) | 11.98 | 86.1 % | 0.107 / 0.077 | 0.946 |
| ours | exact BF16 (fused QKV, cuDNN, compile) | 29.60 | 94.4 % | 0.037 / 0.015 | 0.983 |
| ours | BF16 + DBCache (rdt 0.12, warm-up 8, TaylorSeer) | 17.12 | 95.8 % | 0.043 / 0.018 | 0.978 |
| **ours `fast`** | BF16 steps 0-11, FP8 after, DBCache, compile | **15.44** | **97.2 %** | 0.047 / 0.026 | 0.974 |
| ours | FP8 all steps + DBCache | 12.43 | 95.8 % | 0.069 / 0.045 | 0.969 |
| ours | FP8 + SageAttention 2 all steps + DBCache | 11.37 | 91.7 % | 0.091 / 0.066 | 0.963 |

Reading the pose column: two exact-math BF16 systems (vLLM-Omni best, ours exact) score 97.2 % and 94.4 %, so at
n = 72 differences of a few points are seed-level bifurcations on hard poses plus judge noise, not system quality.
Only clearly lower rows (SGLang + cache-dit 86 %, ours FP8+Sage+cache 92 %) indicate real pose loss.

### lightning4 preset

| system | config | s / image | pose agreement | LPIPS mean / median | DINO |
|---|---|---:|---:|---:|---:|
| diffusers (reference) | stock BF16 | 2.90 | ref | 0 | 1 |
| vLLM-Omni 0.34.0 | LoRAs pre-fused | 2.27 | 100 % | 0.031 / 0.023 | 0.988 |
| diffusers + torchao FP8 | image stream only (repaired) | 1.87 | 98.6 % | 0.060 / 0.039 | 0.980 |
| **ours `turbo`** | step 1 BF16, steps 2-4 FP8 + SageAttention 2, compiled VAE/TE | **1.72** | 97.2 % | 0.037 / 0.025 | 0.986 |
| ours `turbo-max` | all steps FP8 + SageAttention 2 | **1.59** | 97.2 % | 0.073 / 0.048 | 0.973 |
| ours (variant) | all steps FP8 + cuDNN | 1.69 | 98.6 % | 0.055 / 0.040 | 0.980 |
| ours (variant) | step 1 BF16, FP8 + cuDNN after | 1.85 | 97.2 % | 0.035 / 0.025 | 0.987 |


## Final shipped modes (72-image set, `engine/api.py` configs incl. 2D VAE)

| mode | preset | s / image | pose agreement | LPIPS mean | DINO | result |
|---|---|---:|---:|---:|---:|---|
| `exact` | fal | 27.70 | 97.2 % | 0.036 | 0.986 | `results/20261217-103531_fast_fal_RTXPRO6000_x72_final_exact.json` |
| `quality` (rdt 0.12) | fal | 16.15 | 94.4 % | 0.050 | 0.977 | `results/20261217-110607_fast_fal_RTXPRO6000_x72_final_quality.json` |
| `quality` (rdt 0.14) | fal | 15.20 | 95.8 % | 0.047 | 0.978 | `results/20261217-142246_fast_fal_RTXPRO6000_x72_quality14.json` |
| (rejected) `quality` rdt 0.16 | fal | 15.36 | 91.7 % | 0.058 | 0.971 | `results/20261217-142343_fast_fal_RTXPRO6000_x72_quality16.json` |
| `balanced` (rdt 0.16) | fal | 13.64 | 93.1 % | 0.058 | 0.969 | `results/20261217-101546_fast_fal_RTXPRO6000_x72_final_balanced.json` |
| `balanced` (DBCache rdt 0.14, TaylorSeer, kernels) | fal | 13.58 | 95.8 % | 0.049 | 0.977 | `results/20261217-151130_fast_fal_RTXPRO6000_x72_balanced14.json` |
| `balanced` (cache rdt 0.20, warm-up 4) | fal | 11.20 | 97.2 % | 0.051 | 0.972 | `results/20261217-153452_fast_fal_RTXPRO6000_x72_fast20rdt.json` |
| `fast` | fal | 10.46 | 95.8 % | 0.064 | 0.962 | `results/20261217-101209_fast_fal_RTXPRO6000_x72_final_fast.json` |
| (option) `fast` + SageAttention 2 in FP8 steps | fal | 10.06 | 95.8 % | 0.068 | 0.957 | `results/20261217-113331_fast_fal_RTXPRO6000_x72_fast_sage.json` |
| (option) `fast` with FP8 from step 10 | fal | 10.20 | 95.8 % | 0.065 | 0.959 | `results/20261217-113420_fast_fal_RTXPRO6000_x72_fast_m10.json` |
| `turbo` (before static text encoder) | lightning4 | 1.62 | 100 % | 0.034 | 0.985 | `results/20261217-093441_fast_lightning4_RTXPRO6000_x72_turbo_v.json` |
| `turbo` (static-shape text encoder) | lightning4 | 1.58 | 98.6 % | 0.036 | 0.986 | `results/20261217-124256_fast_lightning4_RTXPRO6000_x72_turbo_testatic.json` |
| `turbo` (+ K/V reuse in step 4, shipped) | lightning4 | 1.47 | 98.6 % | 0.037 | 0.984 | `results/20261217-221031_fast_lightning4_RTXPRO6000_x72_turbo_ckv3.json` |
| `turbo-max` (before static text encoder) | lightning4 | 1.48 | 95.8 % | 0.047 | 0.981 | `results/20261217-093449_fast_lightning4_RTXPRO6000_x72_turbomax_v.json` |
| `turbo-max` (static-shape text encoder) | lightning4 | 1.45 | 95.8 % | 0.045 | 0.981 | `results/20261217-130541_fast_lightning4_RTXPRO6000_x72_turbomax_ts.json` |
| `turbo-max` (+ FP8 MLPs in step 1) | lightning4 | 1.37 | 100 % | 0.047 | 0.981 | `results/20261217-193206_fast_lightning4_RTXPRO6000_x72_turbomax_e8mlp.json` |
| `turbo-max` (condition K/V reuse + FP8 step-1 MLPs, no step cache, shipped) | lightning4 | 1.26 | 100 % | 0.045 | 0.981 | `results/20261217-202110_fast_lightning4_RTXPRO6000_x72_turbo_ckv2e8.json` |
| `quality` (K/V reuse from step 13 + own step cache, shipped) | fal | 13.12 | 97.2 % | 0.045 | 0.981 | `results/20261217-215433_fast_fal_RTXPRO6000_x72_bf16_own14_ckv12.json` |
| `balanced` (K/V reuse from step 13 + own step cache, shipped) | fal | 9.09 | 95.8 % | 0.049 | 0.967 | `results/20261217-210813_fast_fal_RTXPRO6000_x72_mix12_own20_ckv12.json` |
| `fast` (K/V reuse from step 5 + own step cache, retired 2026-12-18) | fal | 8.53 | 93.1 % | 0.060 | 0.966 | `results/20261217-212854_fast_fal_RTXPRO6000_x72_mix12_own20_ckv4.json` |
| `fast` (6 real steps + 6 distilled jumps, shipped) | fal | 7.44 | 95.8 % | 0.062 | 0.973 | `results/20261218-093441_fast_hybrid-h4r64-step3000-h6j2.4.4.4.4.4_RTXPRO6000_x72_h6.json` |
| `fast-max` (5 real steps + 6 distilled jumps, shipped) | fal | 6.42 | 91.7 % | 0.066 | 0.972 | `results/20261218-093320_fast_hybrid-h4r64-step3000-h5j3.4.4.4.4.4_RTXPRO6000_x72_h5.json` |

Paired 95 % bootstrap intervals vs each competitor (same images): README "Is the quality difference real?" and
`scripts/paired_compare.py`. Both options of the 2026-12-17 `fast` are statistically indistinguishable from vLLM-Omni + cache-dit
(LPIPS +0.006 [-0.006, +0.017] and +0.003 [-0.011, +0.017]) while 14-15 % faster; `fast` keeps the slightly more
conservative config.

## Held-out and confirmation sets (fal preset)

Held-out: 90 subject-pose pairs the LoRA never trained on, used for choosing the schedule. Confirmation: 144 requests on
48 unseen object categories, run once. Defects: Qwen3-VL-32B (`modal_apps/judge.py::defects`).

| system | held-out s | defects | pose | LPIPS | confirmation s | defects | pose | LPIPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 28-step reference | - | 3.3 % | - | 0 | - | 2.8 % | - | 0 |
| vLLM-Omni + cache-dit | 11.89 | 4.4 % | 93.3 % | 0.074 | 11.83 | 9.0 % | 94.4 % | 0.087 |
| step-cache `fast` (retired) | 8.40 | 7.8 % | 94.4 % | 0.078 | 8.52 | 10.4 % | 95.1 % | 0.084 |
| `fast` | 7.47 | 3.3 % | 94.4 % | 0.064 | 7.44 | 7.6 % | 97.9 % | 0.065 |
| `fast-max` | 6.46 | 4.4 % | 92.2 % | 0.073 | 6.49 | 7.6 % | 95.1 % | 0.072 |

Results: `results/*_heldout_*.json`, `results/*_confirm_*.json`, `results/*_judge_heldout_ref.json`,
`results/*_judge_confirm_ref.json`, `results/*_judge_defects.json`.
