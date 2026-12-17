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
| **ours** | fused QKV, FP8 linears, cuDNN, compile | 21.85 | 0.056 | 0.978 | fail (DINO) | `results/20261217-055411_fast_fal_RTXPRO6000_std_fused.json` |

## lightning4 preset (angles + Lightning 4-step LoRAs, CFG off)

| system | config | s / image | LPIPS mean | DINO | gate | result |
|---|---|---:|---:|---:|---|---|
| diffusers (reference) | stock BF16 | 2.86 | 0 | 1 | ref | `results/20261217-050605_ref_lightning4_RTXPRO6000_std.json` |
| vLLM-Omni 0.34.0 | LoRAs pre-fused | 2.26 | 0.017 | 0.991 | pass | `results/20261217-055428_vllmomni_lightning4_fused_RTXPRO6000_std.json` |
| vLLM-Omni 0.34.0 | + CUDA graph | 2.29 | 0.017 | 0.993 | pass | `results/20261217-055425_vllmomni_lightning4_best_RTXPRO6000_std.json` |
| **ours** | fused QKV, FP8, Sage2 attention, compile | **1.72** | 0.029 | 0.987 | pass | `results/20261217-054610_fast_lightning4_RTXPRO6000_std_sage2.json` |

Notes: vLLM-Omni's FlashAttention-4 backend does not compile for sm_120 (CuTe error), FlashInfer attention needs
nvcc at runtime; its own merged-LoRA mode runs out of memory on 96 GB, so its best rows use a transformer with the
LoRA fused offline (same fusion as `engine/ref.py`). Its `diffusion_use_graph` CUDA-graph run varies by ~0.6 s
between containers.
