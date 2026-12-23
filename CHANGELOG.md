# Changelog: seconds per image per change

1x RTX PRO 6000 Blackwell Server Edition (Modal), 1024x1024 input, fal preset (28 steps, true CFG 4.5, LoRA 1.0),
2 subjects x 3 poses, median of 6 timed images after warm-up. Quality vs the BF16 reference on the same
subjects/poses/seeds (`bench/quality.py`).

| date | change | s / image | ms / transformer forward | LPIPS vs ref | PSNR dB | result |
|---|---|---:|---:|---:|---:|---|
| 2026-12-17 | (probe) per block at 8.4k tokens: linears BF16 4.9 ms / FP8 2.7 / NVFP4 1.5; attention as diffusers runs it (mask → mem-efficient kernel) 8.4 ms vs cuDNN without mask 2.6 ms | - | - | - | - | `results/20261217-044820_kprobe_RTXPRO6000.json` |
| 2026-12-17 | reference: stock diffusers BF16, LoRA fused (text encoder 80 ms, VAE 185 ms, transformer 99 %) | 36.84 | 651 | 0 | - | `results/20261217-045249_ref_fal_RTXPRO6000_base1.json` |
| 2026-12-17 | fast v1: cuDNN attention (mask dropped; no measurable effect), FP8 e4m3 block linears (per-channel W, per-token A, `_scaled_mm`), per-block `torch.compile` | **22.29** | 392 | 0.0087 | 36.7 | `results/20261217-045438_fast_fal_RTXPRO6000_v1.json` |

### std set (6 subjects x 4 poses = 24 images; gate vs BF16 reference, see `bench/quality.py`)

| date | change | s / image | ms / forward | LPIPS mean / median | DINO cos | result |
|---|---|---:|---:|---:|---:|---|
| 2026-12-17 | reference: stock diffusers BF16 | 36.96 | 653 | 0 | 1 | `results/20261217-051957_ref_fal_RTXPRO6000_std.json` |
| 2026-12-17 | fused QKV + FP8 linears + cuDNN + compile (fails gate on DINO: FP8 is visible above the noise floor) | 21.85 | 387 | 0.056 / 0.022 | 0.978 | `results/20261217-055411_fast_fal_RTXPRO6000_std_fused.json` |
| 2026-12-17 | same + SageAttention 2 (fails gate) | 20.10 | 353 | 0.069 / 0.030 | 0.972 | `results/20261217-055325_fast_fal_RTXPRO6000_std_sage2.json` |
| 2026-12-17 | noise floor: same BF16 math, cuDNN kernel, mask dropped, no compile (no speed change: the stock path was already flash-class) | 36.82 | 650 | 0.029 / 0.006 | 0.992 | `results/20261217-054028_fast_fal_RTXPRO6000_std_bf16cudnn.json` |

### smoke-set experiments (2 x 3 images; quality numbers indicative only)

| date | change | s / image | ms / forward | LPIPS mean | DINO cos | result |
|---|---|---:|---:|---:|---:|---|
| 2026-12-17 | NVFP4 MLP linears, no activation global scale: activations > 6x448 clipped, images washed out | 33.43 | 591 | 0.251 | 0.669 | `results/20261217-051620_fast_fal_RTXPRO6000_fp4mlp.json` |
| 2026-12-17 | NVFP4 all block linears, same bug | 28.75 | 507 | 0.242 | 0.603 | `results/20261217-051641_fast_fal_RTXPRO6000_fp4all.json` |
| 2026-12-17 | NVFP4 MLP with per-row global scale (unfused fp32 rescale) | 39.28 | 696 | 0.129 | 0.962 | `results/20261217-052450_fast_fal_RTXPRO6000_fp4mlp2.json` |
| 2026-12-17 | fused QKV processor (bug: list of SDPA backends picked mem-efficient) | 35.65 | 630 | 0.065 | 0.990 | `results/20261217-051844_fast_fal_RTXPRO6000_fused.json` |
| 2026-12-17 | fused QKV processor, cuDNN only | 22.05 | 387 | 0.064 | 0.991 | `results/20261217-053554_fast_fal_RTXPRO6000_fusedcudnn.json` |
| 2026-12-17 | fused QKV + SageAttention 2 (INT8 QK, FP8 PV) | 20.12 | 353 | 0.106 | 0.981 | `results/20261217-053637_fast_fal_RTXPRO6000_sage2.json` |

## Fast track (few-step, not the fal preset; separate rows by D-003)

| date | change | s / image | ms / forward | forwards | LPIPS vs 28-step ref | DINO cos | result |
|---|---|---:|---:|---:|---:|---:|---|
| 2026-12-17 | reference: stock diffusers BF16, lightning4 preset (std set, 24 images) | 2.86 | 651 | 4 | - | - | `results/20261217-050605_ref_lightning4_RTXPRO6000_std.json` |
| 2026-12-17 | fused QKV + FP8 + cuDNN + compile, std set; quality vs the BF16 lightning4 reference: LPIPS 0.025 / median 0.027, DINO 0.989 (pass) | 1.78 | 385 | 4 | - | - | `results/20261217-054445_fast_lightning4_RTXPRO6000_std_fused.json` |
| 2026-12-17 | same + SageAttention 2, std set: LPIPS 0.029, DINO 0.987 (pass) | 1.72 | ~370 | 4 | - | - | `results/20261217-054610_fast_lightning4_RTXPRO6000_std_sage2.json` |
| 2026-12-17 | fused + compiled VAE encoder/decoder (81->44 / 107->70 ms) + compiled text encoder (56->41 ms), smoke set: LPIPS 0.016 vs BF16 lightning ref | 1.73 | 384 | 4 | - | - | `results/20261217-054536_fast_lightning4_RTXPRO6000_vtc.json` |
| 2026-12-17 | fast v1 + lightx2v 4-step Lightning LoRA stacked with the angles LoRA, CFG-free (text encoder 56 ms, VAE 188 ms) | **1.87** | 387 | 4 | 0.081 (max 0.149) | 0.985 | `results/20261217-045813_fast_lightning4_RTXPRO6000_v1.json` |

## 72-image set (6 subjects x 12 poses), pose agreement by VLM judge (see [docs/results.md](docs/results.md))

| date | mode / change | preset | s / image | pose agree | LPIPS mean | DINO | result |
|---|---|---|---:|---:|---:|---:|---|
| 2026-12-17 | exact BF16: fused QKV + cuDNN + compile | fal | 29.60 | 94.4 % | 0.037 | 0.983 | `results/20261217-081634_fast_fal_RTXPRO6000_x72_exact.json` |
| 2026-12-17 | + fused joint-QKV norm/RoPE/cat kernel + cuBLASLt GELU epilogue (`exact`) | fal | **27.99** | 97.2 % | 0.034 | 0.985 | `results/20261217-091932_fast_fal_RTXPRO6000_x72_exact_k.json` |
| 2026-12-17 | BF16 + DBCache (rdt .12, TaylorSeer) | fal | 17.12 | 95.8 % | 0.043 | 0.978 | `results/20261217-075829_fast_fal_RTXPRO6000_x72_bf16_dbc.json` |
| 2026-12-17 | BF16 steps 1-12 then FP8, DBCache rdt .12 | fal | 15.44 | 97.2 % | 0.047 | 0.974 | `results/20261217-070400_fast_fal_RTXPRO6000_x72_mix12_dbc.json` |
| 2026-12-17 | same, rdt .16 | fal | 14.35 | 97.2 % | 0.049 | 0.972 | `results/20261217-082732_fast_fal_RTXPRO6000_x72_mix12_dbc16.json` |
| 2026-12-17 | same + new kernels (`balanced`) | fal | **13.71** | 95.8 % | 0.050 | 0.970 | `results/20261217-090538_fast_fal_RTXPRO6000_x72_balanced_k.json` |
| 2026-12-17 | BF16 steps 1-12 then FP8, cache F1B0 rdt .24 warm-up 4 (`fast`) | fal | **10.55** | 97.2 % | 0.061 | 0.963 | `results/20261217-083724_fast_fal_RTXPRO6000_x72_mix12_dbcv.json` |
| 2026-12-17 | same + new kernels: fewer cache hits on these inputs, slower | fal | 11.17 | 97.2 % | 0.064 | 0.960 | `results/20261217-090136_fast_fal_RTXPRO6000_x72_fastv_k.json` |
| 2026-12-17 | FP8 from step 6, cache rdt .24 | fal | 9.76 | 97.2 % | 0.071 | 0.954 | `results/20261217-083610_fast_fal_RTXPRO6000_x72_mix6_dbcv.json` |
| 2026-12-17 | FP8 all steps + DBCache | fal | 12.43 | 95.8 % | 0.069 | 0.969 | `results/20261217-075213_fast_fal_RTXPRO6000_x72_fp8_dbc.json` |
| 2026-12-17 | FP8 + Sage2 all steps + DBCache | fal | 11.37 | 91.7 % | 0.091 | 0.963 | `results/20261217-075103_fast_fal_RTXPRO6000_x72_fp8sage_dbc.json` |
| 2026-12-17 | all FP8 + Sage2 (old turbo) | lightning4 | 1.59 | 97.2 % | 0.073 | 0.973 | `results/20261217-073715_fast_lightning4_RTXPRO6000_x72_turbo.json` |
| 2026-12-17 | all FP8, cuDNN | lightning4 | 1.69 | 98.6 % | 0.055 | 0.980 | `results/20261217-080013_fast_lightning4_RTXPRO6000_x72_turbo_cudnn.json` |
| 2026-12-17 | step 1 BF16, FP8 + Sage2 after | lightning4 | 1.72 | 97.2 % | 0.037 | 0.986 | `results/20261217-075927_fast_lightning4_RTXPRO6000_x72_turbo_mix1.json` |
| 2026-12-17 | same + new kernels (`turbo`) | lightning4 | **1.67** | 98.6 % | 0.037 | 0.985 | `results/20261217-084331_fast_lightning4_RTXPRO6000_x72_turbo_k.json` |
| 2026-12-17 | `turbo` + Lightning cache preset (`turbo-max`) | lightning4 | **1.55** | 97.2 % | 0.045 | 0.982 | `results/20261217-091427_fast_lightning4_RTXPRO6000_x72_turbo_k_dbcl.json` |
| 2026-12-17 | NVFP4 MLP (fused row-scaled quant) in turbo: slower in-model | lightning4 | 1.98 | - | - | - | `results/20261217-074839_fast_lightning4_RTXPRO6000_x72_turbo_fp4mlp.json` |
| 2026-12-17 | exact single-frame Conv2d VAE path (`vae2d`): encode 44 -> 17 ms, decode 70 -> 25 ms (smoke) | lightning4 | 1.58 | - | 0.012 vs turbo | 0.997 | `results/20261217-092557_fast_lightning4_RTXPRO6000_smk_vae2d.json` |
| 2026-12-17 | `turbo` + static-shape text-encoder compile (TE 54 -> 40 ms) + two-round bench warm-up (outlier gone, max 1.593 s) | lightning4 | **1.58** | 98.6 % | 0.036 | 0.986 | `results/20261217-124256_fast_lightning4_RTXPRO6000_x72_turbo_testatic.json` |
| 2026-12-17 | `turbo-max` + static-shape text encoder (max 1.459 s over 72 requests) | lightning4 | **1.45** | 95.8 % | 0.045 | 0.981 | `results/20261217-130541_fast_lightning4_RTXPRO6000_x72_turbomax_ts.json` |
| 2026-12-17 | `turbo-max` + FP8 MLP linears in the BF16 first step (`early8=mlp_up.mlp_down`; attention projections and cuDNN attention stay BF16). Vs previous `turbo-max`: LPIPS +0.002 [-0.012, +0.010], pose P(same) +0.035 [+0.004, +0.077] (max 1.383 s over 72 requests) | lightning4 | **1.37** | 100 % | 0.047 | 0.981 | `results/20261217-193206_fast_lightning4_RTXPRO6000_x72_turbomax_e8mlp.json` |
| 2026-12-17 | condition-image K/V reuse (`engine/ckv.py`): the condition image's ~4.1k tokens run through the blocks only until step 2; steps 3-4 run noisy + text tokens against the recorded condition K/V. With FP8 step-1 MLPs, no step cache: new `turbo-max`. Vs previous `turbo-max`: LPIPS -0.002 [-0.007, +0.003], pose +0.003 [-0.005, +0.012] (max 1.284 s over 72 requests) | lightning4 | **1.26** | 100 % | 0.045 | 0.981 | `results/20261217-202110_fast_lightning4_RTXPRO6000_x72_turbo_ckv2e8.json` |
| 2026-12-17 | K/V reuse in steps 3-4 alone (`ckv=2`): equal to `turbo-max` 1.37 | lightning4 | 1.35 | 98.6 % | 0.045 | 0.982 | `results/20261217-201229_fast_lightning4_RTXPRO6000_x72_turbo_ckv2.json` |
| 2026-12-17 | K/V reuse in steps 2-4 (`ckv=1`, option, not a mode): equal to torchao FP8 (LPIPS +0.012 [-0.003, +0.024], pose -0.005 [-0.039, +0.034]) but LPIPS +0.019 [+0.007, +0.028] vs `turbo-3`; with FP8 step-1 MLPs too lossy (pose 93 %) | lightning4 | 1.18 | 98.6 % | 0.072 | 0.965 | `results/20261217-201221_fast_lightning4_RTXPRO6000_x72_turbo_ckv1.json` |
| 2026-12-17 | `turbo` + the same FP8 step-1 MLPs (not adopted: LPIPS vs vLLM-Omni +0.014 [+0.004, +0.028], `turbo` keeps parity); FP8 down-projection only: 1.55 s, no better | lightning4 | 1.51 | 98.6 % | 0.045 | 0.983 | `results/20261217-192256_fast_lightning4_RTXPRO6000_x72_turbo_e8mlp2.json` |
| 2026-12-17 | experimental `turbo-3`: the 4-step Lightning LoRA run for 3 steps (LPIPS/DINO/pose vs the 4-step reference; visibly weaker high-angle elevation on the person subject) | lightning4 LoRA, 3 steps | **1.27** | 98.6 % | 0.054 | 0.979 | `results/20261217-131359_fast_lightning3_RTXPRO6000_x72_turbo3.json` |
| 2026-12-17 | `quality`: BF16 + DBCache rdt 0.14 (was 0.12: 16.15 s); rdt 0.16 no faster and worse | fal | **15.20** | 95.8 % | 0.047 | 0.978 | `results/20261217-142246_fast_fal_RTXPRO6000_x72_quality14.json` |
| 2026-12-17 | `balanced` with DBCache threshold 0.14 (was 0.16): faster and back to cache-dit quality | fal | **13.58** | 95.8 % | 0.049 | 0.977 | `results/20261217-151130_fast_fal_RTXPRO6000_x72_balanced14.json` |
| 2026-12-17 | `balanced` = BF16 steps 1-12, FP8 after, cache F1B0 rdt 0.20 warm-up 4: dominates the rdt-0.14 build (13.58 s) and is closer to the reference than vLLM-Omni + cache-dit (LPIPS -0.012 [-0.023, -0.001]) | fal | **11.20** | 97.2 % | 0.051 | 0.972 | `results/20261217-153452_fast_fal_RTXPRO6000_x72_fast20rdt.json` |
| 2026-12-17 | own first-block residual step cache (`engine/ckv.py`, DBCache F1B0 semantics) in the `fast` config, no K/V reuse: same as cache-dit's (LPIPS +0.000 [-0.008, +0.010] vs `fast`) | fal | 10.38 | 97.2 % | 0.064 | 0.961 | `results/20261217-204814_fast_fal_RTXPRO6000_x72_mix12_own24.json` |
| 2026-12-17 | BF16 1-12 / FP8 after, no step cache, without / with condition-image K/V reuse from step 13: reuse costs no quality | fal | 24.69 / 19.22 | 95.8 % (with) | 0.044 / 0.041 | 0.981 / 0.982 | `results/20261217-211026_fast_fal_RTXPRO6000_x72_mix12.json`, `results/20261217-210145_fast_fal_RTXPRO6000_x72_mix12_ckv12.json` |
| 2026-12-17 | `balanced` = BF16 1-12, FP8 after, K/V reuse from step 13, own step cache rdt 0.20 warm-up 4: equal to the 11.20 s build (LPIPS -0.002 [-0.009, +0.004]), closer to the reference than vLLM-Omni + cache-dit (-0.013 [-0.024, -0.006]); rdt 0.24 is no faster (9.06 s) | fal | **9.09** | 95.8 % | 0.049 | 0.967 | `results/20261217-210813_fast_fal_RTXPRO6000_x72_mix12_own20_ckv12.json` |
| 2026-12-17 | `fast` = `balanced` with K/V reuse from step 5: equal to vLLM-Omni + cache-dit (LPIPS -0.002 [-0.014, +0.008], pose -0.030 [-0.082, +0.019]); reuse from step 7 (8.09 s) measurably lowers pose agreement (-0.043 [-0.082, -0.015]); + SageAttention 2 (8.28 s) too (-0.049 [-0.103, -0.004]), so `fast-max` is retired | fal | **8.53** | 93.1 % | 0.060 | 0.966 | `results/20261217-212854_fast_fal_RTXPRO6000_x72_mix12_own20_ckv4.json` |
| 2026-12-17 | `quality` = BF16 math, K/V reuse from step 13, own step cache rdt 0.14 warm-up 8 (no TaylorSeer): equal to the 15.20 s build (LPIPS -0.002 [-0.005, +0.001]) and to cache-dit | fal | **13.12** | 97.2 % | 0.045 | 0.981 | `results/20261217-215433_fast_fal_RTXPRO6000_x72_bf16_own14_ckv12.json` |
| 2026-12-17 | `turbo` + condition-image K/V reuse in step 4 only (`ckv=3`): equal to the 1.58 s build (LPIPS +0.001 [-0.002, +0.004], pose -0.005 [-0.011, +0.000]) and to vLLM-Omni (LPIPS +0.006 [-0.000, +0.012], borderline) | lightning4 | **1.47** | 98.6 % | 0.037 | 0.984 | `results/20261217-221031_fast_lightning4_RTXPRO6000_x72_turbo_ckv3.json` |
| 2026-12-17 | `fast` with up to 4 consecutive cached steps: pose agreement measurably below vLLM-Omni + cache-dit (-0.046 [-0.091, -0.011]); not adopted | fal | 8.04 | 93.1 % | 0.068 | 0.963 | `results/20261217-221922_fast_fal_RTXPRO6000_x72_mix12_own20m4_ckv4.json` |
| 2026-12-18 | serving: Modal memory snapshot incl. GPU memory of the loaded, compiled, pre-warmed engine (`TORCHINDUCTOR_COMPILE_THREADS=1`: the compile-worker subprocess pool blocks snapshots). Cold start to ready 262-324 s (5 builds) -> 12-74 s (4 restores); restored outputs bit-identical to the snapshotted container's | lightning4 (`turbo`) | 1.47-1.50 | - | - | - | `results/20261218-011936_snapshot_turbo_RTXPRO6000.json` |
| 2026-12-18 | `fast` = 6 real steps (BF16, CFG) + 6 distilled jumps without CFG (FP8 + SageAttention 2, K/V reuse), no step cache. Confirmation set (144 images, unseen categories) vs vLLM-Omni + cache-dit: LPIPS -0.022 [-0.036, -0.011], defects -0.006 [-0.046, +0.032], pose +0.020 [-0.015, +0.057] | fal + distilled LoRA | **7.44** | 95.8 % | 0.062 | 0.973 | `results/20261218-093441_fast_hybrid-h4r64-step3000-h6j2.4.4.4.4.4_RTXPRO6000_x72_h6.json` |
| 2026-12-18 | `fast-max` = the same with 5 real steps. Confirmation set vs vLLM-Omni + cache-dit: LPIPS -0.015 [-0.027, -0.006], defects -0.007 [-0.039, +0.026], pose +0.002 [-0.031, +0.039] | fal + distilled LoRA | **6.42** | 91.7 % | 0.066 | 0.972 | `results/20261218-093320_fast_hybrid-h4r64-step3000-h5j3.4.4.4.4.4_RTXPRO6000_x72_h5.json` |
