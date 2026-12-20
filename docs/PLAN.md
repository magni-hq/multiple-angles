# Engine plan

Target: Qwen-Image-Edit-2511 + `fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA` on one RTX PRO 6000 Blackwell
(sm_120, 96 GB GDDR7). Workload: one 1024x1024 reference image + a pose prompt `<sks> [azimuth] [elevation] [distance]`.

## Where the time goes (to be confirmed by `modal_apps/baseline.py`)

* Transformer: 60 MMDiT blocks, 3072 hidden, ~20B params. Joint sequence at 1024²: 4096 target tokens +
  ~4096 reference-image tokens + ~200-300 text/vision tokens ≈ 8.4k. ≈ 340 TFLOP linear + ~50 TFLOP attention
  per forward. fal defaults (28 steps, true CFG 4.5) = 56 forwards per image.
* Text encoder: Qwen2.5-VL-7B over prompt + condition image, twice (positive + negative " ").
* VAE: encode the reference image, decode the output.

## Two tracks, reported separately

**Exact track** (fal parity: 28 steps, CFG 4.5, same scheduler). Must match the BF16 reference images within the
quality gate (D-003). Levers, roughly in expected-payoff order:

1. **FP8 (e4m3) weights + activations** for every transformer linear, per-channel/per-token scales, LoRA fused
   into the BF16 weights first. sm_120 FP8 tensor cores ≈ 2x BF16. Check whether NVFP4 (W4A4, SVDQuant-style
   low-rank residual) holds quality; that is another ~2x on the GEMMs.
2. **CFG batching**: positive and negative passes as one batch-2 forward (one weight read per step).
   Different text lengths → pad/mask or varlen attention.
3. **Attention**: FlashAttention / cuDNN SDPA tuned for sm_120 (8.4k tokens, 24 heads x 128);
   evaluate SageAttention-style FP8/FP4 QK and PV against the gate.
4. **Fusion**: AdaLN modulate + norm + quant into one kernel, gated residual into GEMM epilogues, RoPE into the
   QKV epilogue, QK-norm fused. torch.compile max-autotune as the floor, hand kernels where it falls short.
5. **Step-invariant work**: `zero_cond_t` gives reference-image tokens t=0 modulation, so their AdaLN shift/scale is
   the same every step: compute once per request. Negative-prompt embeddings (" " + image) are per-image constant.
   Text-encoder vision tower output is per-image constant across poses (multi-angle requests reuse one image).
6. **CUDA graphs** for the whole denoise step; text encoder in FP8; VAE decode tiled/channels-last + compiled.
7. **Step caching** (first-block / DBCache / TaylorSeer-style) only if it passes the gate: report as its own row.

**Fast track** (few-step): lightx2v 4-step Lightning LoRA stacked with the angles LoRA, CFG-free (4 forwards),
on top of the exact-track kernels. Gate it on pose adherence + similarity to the 28-step reference; if Lightning
fights the angles LoRA, distil our own few-step student on angle data (later).

## Multi-angle batching

A common request is several poses of one image (fal's UI, turntables). Same image ⇒ shared VAE encode, shared
vision-tower features, shared negative branch; poses batch along the batch dim so one weight read serves all of
them. Throughput row: "N poses of one image" wall time.

## Competitor bar (published, see docs/SOURCES.md)

fal (no latency published), WaveSpeed ~12-15 s, SGLang 1xB200 35.3 s (default steps),
vLLM-Omni H100 13.8 s / 3.6 s with Cache-DiT (512², 20 steps). We also measure SGLang Diffusion and diffusers
+ torch.compile ourselves on the same RTX PRO 6000 with identical settings.

## Next

Shipped modes are unchanged. Real guidance for the first 1-3 steps with the `g6r64` LoRA after it lost on pose or defects (D-035).
One-pass guidance in all six steps is clean and takes 4.49 s, so the remaining problem is pose, set by the LoRA's error in steps 0-2.
Training those steps against the live teacher barely moved that error (D-036). On 240 new images judged by
the requested pose, neither one-pass guidance in all six steps (pose, narrowly) nor after two real steps (splintered images) passed the
rule set beforehand (D-038). Distribution-matching training
stopped at its first check: the critic learned nothing measurable beyond the LoRA itself (D-039). Regression on the
live teacher at 512 px learned there but did not carry over to 1024 px (D-040). The search for a faster trained mode is closed; a much
longer regression run at 1024 px is the one variant not ruled out.

Non-square inputs pass for `fast` and `fast-max` (D-041). Still untested for them: restoring from a snapshot (measured for `turbo`).
