# Decision log

Each entry: context → decision → consequence. Newest last.

**D-001 (2026-12-17) Target and scope.** Goal: the fastest single-GPU inference engine for fal's Multiple
Angles LoRA on one NVIDIA RTX PRO 6000 Blackwell (96 GB, sm_120), at output quality that matches the
reference diffusers pipeline. Every headline number is measured on that GPU; other GPUs are only used
for quick correctness checks and are labelled as such.

**D-002 (2026-12-17) Repository layout** (`engine/`, `modal_apps/`, `bench/`,
`results/*.json`, generated README tables, `CHANGELOG.md` per build).
All GPU work runs on Modal.

**D-003 (2026-12-17) Quality gate before speed claims.** A speed row counts only if its images pass the
quality gate against the reference pipeline at the reference settings (same prompts, seeds, input
images): LPIPS / DINO similarity to the reference output and the camera-pose prompt adherence check in
`bench/`. Faster-but-different variants (few-step distillation, 4-bit weights) are reported as separate
rows with their quality numbers next to them, never mixed into the exact-settings headline.

**D-004 (2026-12-17) Plain NVFP4 (W4A4) parked for the exact track.** Own NVFP4 path works bit-exactly
(Triton activation quant == PyTorch reference; `_scaled_mm` == dequantized matmul to 1.8e-7), but per-linear
error is ~13 % (FP8: 3.5 %). End to end on the fal preset: MLP-only NVFP4 without an activation global scale
clipped activations above 6x448 and washed images out (DINO 0.67); with a per-row global scale it is
LPIPS 0.129 / DINO 0.962 vs the BF16 reference (gate: 0.10 / 0.95) and slower (unfused fp32 rescale).
Next attempt only with SVDQuant-style low-rank outlier branch + smoothing and the rescale fused into the GEMM
epilogue; meanwhile FP8 stays the exact-track format.

**D-005 (2026-12-17) SageAttention 2 for sm_120 built from source** (setup.py forced to C++20 for torch 2.15
headers; gcc instead of the clang that Modal's bundled Python defaults to). Kernel probe at 8.4k tokens:
INT8-QK/FP8-PV 1.68 ms vs cuDNN BF16 2.53 ms (cos 0.9992 on synthetic Q/K/V). SageAttention 3 (FP4) 1.52 ms
but cos 0.93: rejected without end-to-end evidence.

**D-006 (2026-12-17) Attention processor pitfall.** Passing a *list* of SDPA backends lets torch pick the
memory-efficient kernel over cuDNN (6.9 vs 2.45 ms per block); the engine always passes exactly one backend.
