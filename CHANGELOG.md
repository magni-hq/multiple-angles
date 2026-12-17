# Changelog: seconds per image per change

1x RTX PRO 6000 Blackwell Server Edition (Modal), 1024x1024 input, fal preset (28 steps, true CFG 4.5, LoRA 1.0),
2 subjects x 3 poses, median of 6 timed images after warm-up. Quality vs the BF16 reference on the same
subjects/poses/seeds (`bench/quality.py`).

| date | change | s / image | ms / transformer forward | LPIPS vs ref | PSNR dB | result |
|---|---|---:|---:|---:|---:|---|
| 2026-12-17 | (probe) per block at 8.4k tokens: linears BF16 4.9 ms / FP8 2.7 / NVFP4 1.5; attention as diffusers runs it (mask → mem-efficient kernel) 8.4 ms vs cuDNN without mask 2.6 ms | - | - | - | - | `results/20261217-044820_kprobe_RTXPRO6000.json` |
| 2026-12-17 | reference: stock diffusers BF16, LoRA fused (text encoder 80 ms, VAE 185 ms, transformer 99 %) | 36.84 | 651 | 0 | - | `results/20261217-045249_ref_fal_RTXPRO6000_base1.json` |
| 2026-12-17 | fast v1: drop all-true text mask + cuDNN attention, FP8 e4m3 block linears (per-channel W, per-token A, `_scaled_mm`), per-block `torch.compile` | **22.29** | 392 | 0.0087 | 36.7 | `results/20261217-045438_fast_fal_RTXPRO6000_v1.json` |

## Fast track (few-step, not the fal preset; separate rows by D-003)

| date | change | s / image | ms / forward | forwards | LPIPS vs 28-step ref | DINO cos | result |
|---|---|---:|---:|---:|---:|---:|---|
| 2026-12-17 | fast v1 + lightx2v 4-step Lightning LoRA stacked with the angles LoRA, CFG-free (text encoder 56 ms, VAE 188 ms) | **1.87** | 387 | 4 | 0.081 (max 0.149) | 0.985 | `results/20261217-045813_fast_lightning4_RTXPRO6000_v1.json` |
