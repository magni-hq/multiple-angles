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

**D-007 (2026-12-17) MXFP8 rejected.** Own MXFP8 path (E8M0 scale per 32, Triton activation quant, scale layout
validated: `_scaled_mm` == dequantized matmul to 7e-8) is ~30 % slower than row-wise FP8 in cuBLAS on sm_120
(mlp_up 1.26 vs 0.95 ms) and, with the OCP scale rule (amax/s in [256, 512) saturating at 448), not more
accurate (4.9 % vs 3.5 % relative error with outlier channels). `results/20261217-055635_mxfp8test_RTXPRO6000.json`.

**D-008 (2026-12-17) Gate decisions on the std set only.** The noise floor (same math, different attention
kernel) has a heavy per-image tail (3/24 images LPIPS > 0.1), so 6-image smoke means are not decision-grade.
Per-layer numerics choices are made with `modal_apps/numerics_probe.py` (replayed real transformer inputs,
relative error of the noise prediction vs BF16), which has no chaotic divergence.

**D-009 (2026-12-17) Exact-tier gap to vLLM-Omni explained and closed.** Kernel-level profiles of both stacks
(`modal_apps/vllm_omni_profile.py`): identical cuBLAS GEMMs and cuDNN SDPA; vLLM-Omni's ~4 % edge per forward comes
from one fused Triton QK-RMSNorm + RoPE + joint-concat kernel (175 us vs our ~480 us in ~5 kernels) and CUDA graphs.
We added `engine/kernels/joint_qkv.py` (same rounding points as diffusers; 0.26 % rel. diff vs the unfused path) and
the cuBLASLt tanh-GELU epilogue for BF16 MLP up-projections (vLLM-Omni does not do this). One compiled BF16 block:
8.97 -> 8.32 ms (`results/*_blockprobe_cudnn_RTXPRO6000.json`).

**D-010 (2026-12-17) Quality reporting.** Pixel similarity to one reference cannot separate harmless per-seed
changes from wrong camera angles; the headline quality column is VLM pose agreement (`bench/pose_judge.py`, judge
controls 97.2 % / 95.8 %), with LPIPS/DINO alongside. At n = 72 a few points of pose agreement are noise (two
exact-math systems: 97.2 % and 94.4 %).

**D-011 (2026-12-17) Known tail-latency issue in `turbo` / `turbo-max`.** Every 72-image run that mixes cuDNN
attention (BF16 steps) with SageAttention 2 (FP8 steps) has exactly one request ~0.8-1 s slower (always the 11th
timed request, in the transformer), although that prompt was warmed; all-Sage and all-cuDNN runs never show it, and
`expandable_segments` does not change it. Medians/p90 are unaffected (turbo p90 1.62 s, max 2.6 s). Open.
Update: `gc.collect(); gc.freeze()` after warm-up (now in `Engine.prewarm`) lowers the median (1.62 -> 1.59 s) and the
stall (+1.0 -> +0.6 s); the stalled prompt had compiled during warm-up and still pays ~0.6 s once more in the
transformer on its next use, consistent with a per-shape plan cache being rebuilt when cuDNN and Sage alternate.

**D-012 (2026-12-17) Exact Conv2d VAE path.** The causal 3D VAE on a single frame reduces exactly to Conv2d on the
last temporal kernel slice (`fast.install_vae2d`): encode 44 -> 17 ms, decode 70 -> 25 ms; outputs equal up to
summation order (LPIPS 0.012 vs the Conv3d path, 6 images). Enabled in every API mode.

**D-013 (2026-12-17) Static step-computation masks rejected.** cache-dit's static "fast" mask (11 of 28 steps
computed, TaylorSeer o1) with BF16->FP8 at step 12 or 8: 11.0 / 10.7 s, pose agreement 97.2 %, but LPIPS 0.19
(vs 0.061 for dynamic DBCache at 10.55 s). Deterministic latency is not worth that quality loss here.

**D-014 (2026-12-17) NVFP4 closed; max-autotune not adopted.** One compiled block (fused QKV kernel + GELU
epilogue): FP8 linears 5.86 ms; NVFP4 MLP 5.60 ms (-4.5 %), NVFP4 all 5.48 ms (-6.5 %), but the block's output error
vs BF16 rises from 9 % to 16 % / 30 %. Inductor `max-autotune-no-cudagraphs`: BF16 block 7.94 -> 7.96 ms (none),
FP8 block 6.04-6.19 -> 5.85 ms (inside the ~3 % container-to-container spread); not worth the compile time.
Hosted APIs (fal, WaveSpeed, Replicate) were not measured.

**D-015 (2026-12-17) Persistent compile cache on a Modal volume rejected.** TORCHINDUCTOR/TRITON cache dirs on the
data volume, committed after warm-up: second container's turbo start-up was load 74.7 s + warm 115.4 s vs 84.8 +
88.7 s for the first (cold) one, i.e. no gain (Dynamo still re-traces; many small files on a network volume).
Cold start stays ~3 min per container (load + compile + pre-warm of every pose length).

**D-016 (2026-12-17) D-011 resolved: the turbo stall was a torch.compile recompile.** `TORCH_LOGS=recompiles` showed
a guard miss on text length 219 in the BF16 state. Two causes: (1) pre-warm deduplicated prompts by raw token
count, but the encoded length (prompt inside the chat template with the condition image) differs due to BPE merges
at the template boundary; (2) the guards on the per-step precision flag did not always yield every (length x
precision) variant in one pass. `Engine.prewarm` now enumerates the encoder's true output lengths for all 96 poses
and repeats warm rounds (at least two) until no length is slower than 1.25x the round's best. Serving check after the
fix: turbo 1.600-1.610 s, fast 10.34-10.38 s on every request (`modal_apps/stall_profile.py`: 12/12 requests
1.60-1.63 s). The x72 benchmark warm-up warms the timed poses directly and is unaffected except for its one
outlier, which this explains.

**D-017 (2026-12-17) The composition step needs accurate attention too.** `turbo` with SageAttention 2 also in the
BF16 first step (removes the cuDNN/Sage alternation): 1.56 s vs 1.62 s, but paired vs `turbo` LPIPS +0.041
[+0.024, +0.060] and pose P(same) -0.052 [-0.105, -0.011] (both significant). Not adopted: step 1 keeps BF16 linears
and cuDNN attention (`results/20261217-123455_fast_lightning4_RTXPRO6000_x72_turbo_sageall.json`).

**D-018 (2026-12-17) Fewer steps: yes for Lightning, no for the fal preset.** The 4-step Lightning LoRA at 3 steps
(`turbo-3`, experimental): 1.27 s, statistically equal to torchao FP8 at 4 steps vs the 4-step reference (LPIPS
-0.007 [-0.016, +0.004], pose 0.000 [-0.010, +0.010]); visibly weaker high-angle elevation on the person subject.
The fal preset at 20 instead of 28 steps (fast recipe, FP8 from step 9): 8.56 s but LPIPS 0.139, pose 91.7 %
(vs vLLM-Omni + cache-dit: LPIPS +0.076 [+0.042, +0.115]); step caching removes redundant steps far more gracefully
than a shorter schedule (`results/20261217-133446_fast_fal20_RTXPRO6000_x72_fast20.json`).

**D-019 (2026-12-17) Cache tuning.** `quality` (BF16 + DBCache, TaylorSeer o1): residual threshold 0.12 -> 0.14 gives
16.15 -> 15.20 s at unchanged quality vs cache-dit (LPIPS +0.001 [-0.008, +0.010]); 0.16 is no faster (15.36 s) and
worse (+0.013 [+0.005, +0.022]). TaylorSeer on top of the aggressive `fast` cache (rdt 0.24, warm-up 4): same speed
(10.44 s) but LPIPS 0.109 (+0.047 [+0.031, +0.065] vs vLLM-Omni + cache-dit): extrapolating across long cached runs
amplifies errors; `fast` keeps TaylorSeer off.

**D-020 (2026-12-17) Whole-transformer CUDA graphs: not worth it.** `engine/graphs.py` captures one graph per
(shapes, precision state); it needs the zero_cond_t `modulate_index` cached per image shape (diffusers rebuilds it
from a Python list each forward, a host-to-device copy that is illegal during capture). With all 8 turbo graphs
captured: 1.582 s vs 1.594 s eager on the same warmed engine (-0.8 %): the per-block compiled forward is already
GPU-bound, so launch overhead is not where the time goes. Graphed and eager outputs also differ (mean 3.0 / 255 per
pixel), not yet explained. Kept opt-in (`cudagraph=1`), off in every mode
(`results/*_graphprobe_turbo_RTXPRO6000.json`).

**D-021 (2026-12-17) The composition step tolerates FP8 MLPs, not FP8 attention projections.** D-017 showed step 1
needs accurate attention. Splitting the linears: FP8 MLP up/down projections in step 1 (attention projections and
cuDNN attention stay BF16) cut `turbo` 1.58 -> 1.51 s with pose agreement unchanged (98.6 %) but LPIPS vs
vLLM-Omni +0.014 [+0.004, +0.028], so `turbo` keeps BF16 to hold parity. On `turbo-max` (already a fidelity-for-speed
mode) it gives 1.45 -> 1.37 s at equal LPIPS and better pose agreement than before (+0.035 [+0.004, +0.077]):
adopted there. FP8 down-projection alone: 1.55 s, no quality gain; all step-1 linears FP8 in blocks 20-59: worse
LPIPS. Implementation note: the per-linear choice must be a bool resolved at load; reading a per-block index inside
the compiled block made torch.compile specialise on 60 index values, hit its recompile limit and fall back to eager
on most requests (2.28 s). On the fal preset (`fast` + FP8 MLPs in its 12 BF16 steps): 10.46 -> 9.26 s, but LPIPS vs
vLLM-Omni + cache-dit +0.019 [+0.004, +0.033] and pose agreement 91.7 % (-0.057 [-0.118, +0.001]): the 28-step
composition phase is more precision-sensitive than Lightning's single step; not adopted
(`results/20261217-195632_fast_fal_RTXPRO6000_x72_fast_e8mlp.json`).

**D-022 (2026-12-17) Condition-image K/V reuse.** Half of each forward's tokens are the condition image's latents,
modulated as a clean image (`zero_cond_t`) and changing only through joint attention. `engine/ckv.py` records every
block's condition K/V (after QK-norm + RoPE) in the full-sequence steps and, from step K on, runs only the noisy
image + text tokens through the blocks, attending to the recorded K/V: an FP8 Lightning step drops from ~370 to
~170 ms. Control: recording every step without reuse reproduces `turbo` (same per-image LPIPS). Reusing from step 3
(record in steps 1-2) is statistically equal to the cached `turbo-max`; with FP8 step-1 MLPs (D-021) it is 1.26 s and
equal to the 1.37 s `turbo-max` (LPIPS -0.002 [-0.007, +0.003], pose +0.003 [-0.005, +0.012]), with no step cache, so
it replaces it. Reusing from step 2 (K/V recorded on pure noise): 1.18 s, torchao-FP8-level fidelity; kept as an option
(`ckv=1`). Not yet tried on the fal preset (CFG: separate records per branch are implemented; step caching is not
combined with it).

**D-023 (2026-12-17) K/V reuse on the fal preset; own step cache; mode line-up.** On the 28-step preset, reusing the
condition K/V from step 13 (BF16 1-12, FP8 after, no step cache) costs nothing measurable (LPIPS 0.041 vs 0.044
without reuse; 19.2 vs 24.7 s). cache-dit's DBCache wraps the stock block forwards, so `engine/ckv.py` carries its own
first-block residual cache with the same semantics (relative mean-abs change of block 0's residual vs the last
computed step, per CFG branch, warm-up, max 3 consecutive cached steps, no TaylorSeer); in the `fast` config without
reuse it matches cache-dit exactly in quality (LPIPS +0.000 [-0.008, +0.010]) and speed (10.38 vs 10.46 s). Together:
`quality` 15.20 -> 13.12 s, `balanced` 11.20 -> 9.09 s and `fast` 10.46 -> 8.53 s, each statistically equal to the
build it replaces and to its competitor (README). With the cap of 3 consecutive cached steps binding, a higher
threshold (0.24) is not faster; the remaining time is mostly the computed BF16 composition steps, which is why moving
the reuse start earlier helps `fast`. Limits found: reuse from step 7 or SageAttention on top lowers pose agreement
measurably vs vLLM-Omni + cache-dit, so `fast-max` was retired, as was the experimental `turbo-3` (slower than the
new `turbo-max` at lower quality).

**D-024 (2026-12-17) `turbo` reuses the condition K/V in its last step.** `ckv=3` (record in steps 1-3, reuse in step
4): 1.58 -> 1.47 s, statistically equal to the previous `turbo` and to vLLM-Omni Lightning (LPIPS +0.006
[-0.000, +0.012]: the interval just reaches 0, so this is the borderline of the parity claim; pose -0.007
[-0.033, +0.012]). Reuse from step 3 (`ckv=2`) is measurably further from the reference than vLLM-Omni and stays a
`turbo-max` feature. On the fal preset, a 4-step cap on consecutive cached steps (8.04 s) lowers pose agreement
measurably; `fast` keeps 3.

**D-025 (2026-12-17) CFG shortcuts do not hold.** (1) The negative-prompt branch attending to the positive branch's
condition K/V of the same step (`ckv_share`): `fast` 8.53 -> 7.54 s, `quality` 13.12 -> 11.08 s, but LPIPS +0.021
[+0.012, +0.032] and +0.040 [+0.028, +0.053] vs the builds they would replace: the condition tokens' states depend on
the prompt. (2) Reusing the negative branch's last prediction in late steps (`cfg_reuse_from`): from step 17 / 21,
LPIPS 0.54 / 0.34, broken images: with guidance 4.5 a stale negative prediction is amplified 3.5x. Reusing the
guidance difference instead (negative = this step's positive minus the last computed positive-negative difference)
from step 21: 7.47 s, LPIPS 0.074, but pose agreement 90.3 %, measurably below vLLM-Omni + cache-dit (-0.067
[-0.122, -0.021]). Both stay options, off in every mode.

**D-026 (2026-12-17) The fal-preset modes are at the quality edge.** `fast` with step-cache warm-up 3 (was 4): 7.60 s
but pose agreement below vLLM-Omni + cache-dit (-0.037 [-0.070, -0.010]); warm-up 2 with K/V reuse from step 4:
6.99 s, LPIPS +0.037 [+0.022, +0.053]; `quality` with K/V reuse from step 9 instead of 13: no faster (13.15 s), the
cache then skips fewer steps. What remains in these modes is mostly the computed BF16 composition steps, whose
kernels are near this GPU's limits: BF16 GEMMs ~590 TFLOPS, cuDNN attention ~360 TFLOPS at 8.4k tokens,
elementwise ~15 % of a block, and whole-forward CUDA graphs gain < 1 % (D-020).

**D-027 (2026-12-18) Precision and resolution of the composition steps are not negotiable.** (1) Numerics probe
(replayed real fal-preset inputs, relative error of the noise prediction vs BF16, emulated FP8): weight-only FP8
already gives 1.3 % at step 1 (full FP8 1.9-2.0 %); per-128-group scales reduce the mean error only from 5.8 to 5.0 %
(activations) / 6.1 to 5.3 % (both); keeping blocks 0-1 in BF16 helps more than any granularity. So finer FP8 cannot
make the composition steps safe. (2) Low-resolution composition (`engine/loop.py`: the first K steps at half width and
height with the condition image at half size, then x0 upsampled and re-noised with the reference run's
full-resolution noise): 5.4-6.9 s instead of 8.5 s on the `fast` recipe, sharp images, but on the 6-image screen the
"right side view" sneaker comes out mirrored for every K tried (2, 4, 6, 8) and at 0.5 area too (LPIPS 0.24-0.29 on
that image); the pose is decided at the first steps and depends on resolution. Rejected after the 6-image screen;
the loop stays (K = 0 reproduces the stock pipeline image for image). Same for `turbo`: its single BF16 first step at
half size gives 1.12 s instead of 1.48 s but LPIPS 0.107 vs 0.016 on the screen (one image 0.36); at 0.5 area 1.23 s
and 0.093.

**D-028 (2026-12-18) Cold start: restore a memory snapshot instead of rebuilding.** Every container used to load the
weights, compile and pre-warm (3.5-5.5 min) before its first request. `serve.py` now runs that in
`@modal.enter(snap=True)` with `enable_memory_snapshot` and Modal's experimental GPU snapshot, so later cold starts
restore the warmed process and GPU memory (~70 GB). The first attempt never produced a snapshot; with Inductor's
compile workers forced in-process (`TORCHINDUCTOR_COMPILE_THREADS=1`; a live subprocess pool blocks the snapshot) it
did. Over two deployments with that setting: 5 cold starts built from scratch (ready after 262-324 s), the 4 that
restored were ready after 12, 36, 38 and 74 s;
generation after restore 1.46-1.50 s (first call up to 1.69 s) and bit-identical to the source container. Fresh
containers are not bit-identical to each other (kernel selection), so the comparison is against the container the
snapshot came from. Applies to deployed apps only; `modal run` smokes build from scratch.

**D-029 (2026-12-18) Off-the-shelf 8-step Lightning does not reproduce the fal preset's poses.** lightx2v's 8-step
Lightning LoRA stacked with the angles LoRA (CFG off): pose agreement with the fal-preset 28-step output 79.2 %
(stock BF16, 5.68 s) and 75.0 % with this engine's `turbo` treatment (2.81 s), the same as the 4-step LoRA (75 %) and
far below the fal-preset modes (93-97 %; paired -0.20 [-0.30, -0.11] vs vLLM-Omni + cache-dit). The Lightning LoRAs
were distilled from the base model without the angles LoRA and CFG 4.5, so their trajectories settle on different
viewpoints. Next: distil the fal preset itself (`distill/`, `modal_apps/distill_data.py`, `distill_train.py`): 300
new subjects (disjoint from the benchmark's six), 1,800 teacher trajectories from the `exact` engine, a rank-64 LoRA
student that jumps 4 teacher steps per step without CFG (7 steps, 7 forwards instead of 56).

**D-030 (2026-12-18) Distillation works only after the composition steps: the hybrid sampler.** The 7-step student
planned in D-029 failed at its first jump: noise -> composition is so sensitive to the noise that the regression averages
over poses and gives blended views. The later jumps are easy (validation relative MSE 0.0066 for the `h4r64` LoRA at
step 3000). So `engine/loop.py` runs H real steps with CFG and then jumps with the LoRA, without CFG. H = 2 and 3 change
poses. H = 4 (5.45 s) matched vLLM-Omni + cache-dit on LPIPS and pose but showed visible damage (D-031).

**D-031 (2026-12-18) LPIPS and pose agreement do not see damage; a defect judge does.** Contact sheets of the H = 4
hybrid showed smoky edges, ghosting and broken geometry with normal LPIPS and pose scores. Added
`bench/pose_judge.py::defects` (Qwen3-VL-32B, one image at a time); it agreed with by-eye labels on nearly all of ~12
images. On the 90 held-out pairs: reference 3.3 %, vLLM-Omni + cache-dit 4.4 %, step-cache `fast` 7.8 %, H = 4 hybrid
12.2 % (+0.081 [+0.030, +0.141] vs vLLM-Omni + cache-dit). On the 72-image set, FP8 + K/V reuse without a step cache
flags 0 and with it 2.8 % (2 images), so the step cache, not FP8 or K/V reuse, is the likely cause in the 28-step modes;
in the hybrid it is the first jumps.

**D-032 (2026-12-18) `fast` = 6 real steps, `fast-max` = 5.** Schedules screened on the held-out pairs: H = 4 with two
2-step jumps first 5.66 s, 6.7 % defects; H = 4 with only 2-step jumps 6.68 s, 10.0 % and worse LPIPS (the LoRA is
trained on 4-step jumps); H = 5 with a first jump of 3 6.46 s, 4.4 %; H = 6 with a first jump of 2 7.47 s, 3.3 %. H = 5 and
H = 6 then ran once on 144 images of unseen categories under a rule fixed beforehand (not measurably worse than
vLLM-Omni + cache-dit or the previous `fast` on defects, LPIPS or pose). Both passed, with measurably lower LPIPS than
either. H = 6 takes the default name because H = 5's pose agreement on the 72-image set is borderline (-0.051 [-0.116,
+0.005]). Every accelerated system, these included, still shows measurably more defects than the 28-step reference.

**D-033 (2026-12-18) Training the first jump sizes does not reduce defects.** `m4r64`: 1,500 more steps from `h4r64` with the
jumps the hybrid schedules start with (4->6, 5->8, 6->8). Validation error barely moved (0.0043 -> 0.0042), and on the short
jumps it is close to the rounding of the recorded bf16 latents, so images decided. Held-out pairs (90), against the same schedule
with `h4r64`: H = 4 (2.2.4...) defects 5.6 % (-0.005 [-0.043, +0.034]), LPIPS +0.001 [-0.007, +0.010], pose 91.1 % (-0.020
[-0.072, +0.029]); H = 5 (3.4...) defects 5.6 % (+0.002 [-0.050, +0.053]), LPIPS -0.010 [-0.020, -0.002], pose 94.4 %
(+0.026 [-0.027, +0.080]). The goal was fewer defects, so no mode changes; H = 6 was not run. The lower H = 5 LPIPS is a
candidate only, not yet confirmed on unseen images. Next: one forward per composition step (guidance distillation).

**D-034 (2026-12-18) One-pass guidance: clean and fast, but the first steps decide the pose.** `g6r64` (1,500 steps, recorded
CFG velocities of teacher steps 0-5) replaces the 12 forwards of the six CFG steps of `fast` by 6. Held-out pairs: 4.49 s
(`fast` 7.47 s), defects 2.2 % (-0.019 [-0.069, +0.029] vs `fast`), but pose 80.0 % (-0.155 [-0.225, -0.091]) and LPIPS 0.150
(+0.086 [+0.069, +0.105]). Validation error is 4.7 % / 4.5 % / 3.4 % at steps 0-2 and 1-2 % after. Next: real CFG for the
first 1-3 steps, the LoRA after that (`engine/loop.py`, preset suffix `-g<tag>.<step>.<G>`).

**D-035 (2026-12-19) Mixing real and one-pass guidance does not beat the shipped modes.** Real CFG for the first G of the six
composition steps, `g6r64` for the rest; held-out pairs (90), on a second RTX PRO 6000 machine (G = 0: Modal), differences against `fast` (7.47 s
on Modal, 7.52 s on the second machine; 3.3 % defects, 94.4 % pose):

| G | s | defects | pose | LPIPS |
|---|---|---|---|---|
| 0 (D-034) | 4.49 | 2.2 %, -0.019 [-0.069, +0.029] | 80.0 %, -0.155 [-0.225, -0.091] | +0.086 [+0.069, +0.105] |
| 1 | 5.42 | 3.3 %, -0.011 [-0.061, +0.037] | 85.6 %, -0.110 [-0.180, -0.044] | +0.065 [+0.048, +0.082] |
| 2 | 5.85 | 3.3 %, -0.008 [-0.053, +0.037] | 90.0 %, -0.068 [-0.117, -0.023] | +0.031 [+0.023, +0.041] |
| 3 | 6.27 | 8.9 %, +0.025 [-0.027, +0.076] | 94.4 %, -0.019 [-0.059, +0.019] | +0.013 [+0.007, +0.019] |

G = 1 and 2 measurably lose pose agreement. G = 3 keeps it, but contact sheets confirm broken images (torn board, shattered watch
face) and it is only 0.2 s faster than `fast-max`. No mode changes. Pose agreement rises with every real step, so the LoRA's error in
steps 0-2 is what has to shrink.

**D-036 (2026-12-19) Live-teacher regression from `g6r64` does not fix the first steps; stopped.** `distill_online.py` compares the
LoRA with the real CFG velocity on fresh noise, mostly along the LoRA's own trajectory. Drift is the coarse error of a LoRA-alone
rollout against the teacher after steps 0-2 (8 validation trajectories). The rule, set before the second run: continue only if drift ends at least
10 % below the start.

| run | lr | rollouts per update | samples | drift, steps 0-2 | change of the sum |
|---|---|---|---|---|---|
| start (`g6r64`) | - | - | - | .2489 / .2178 / .2119 | - |
| `o3r128` (stopped early) | 1e-4 | 1 | 657 | .2929 / .2625 / .2396 | +17 % |
| `o3b` | 3e-5 | 4 | 604 | .2436 / .2179 / .2106 | -1.0 % |

Neither LoRA was used to generate the held-out images, so pose and defects were not measured. This rules out a short continuation from
`g6r64` at these settings, not every possible regression run. `o3r128` numbers come from its log (no result file).

**D-037 (2026-12-19) Rule for the requested-pose check, written before the run.** Question: does one-pass guidance (`g6h6`, 80 % pose
agreement with the reference) show the wrong camera, or a different but equally valid one? Qwen3-VL-32B picks which of two images matches the
requested pose better, both orders averaged. The check counts only if the judge is right on at least 80 % of controls (reference at the
requested pose against the same subject's other poses). `g6h6` minus `fast`, preference over the reference, paired 95 % interval:
entirely below 0 = really worse; lower end above -0.05 = only different; otherwise undecided. Diagnostic only: the shipping bar stays the same.

Result: the judge passes its control (83.1 % of 450 pairs). Preference over the reference, 0.5 = no preference:

| system | s | mean preference | minus `fast` |
|---|---|---|---|
| `fast` | 7.5 | 0.431 | - |
| `g6h6` (one-pass, G = 0) | 4.49 | 0.386 | -0.045 [-0.101, +0.015] |
| G = 1 | 5.42 | 0.413 | -0.018 [-0.073, +0.039] |
| G = 2 | 5.85 | 0.424 | -0.007 [-0.054, +0.042] |

`g6h6` is undecided under the rule (the rows for G = 1 and 2 were not part of it). A blind look at its 18 low-agreement images, by an
AI reviewer: reference clearly better in 4, one-pass clearly better in 3, reference slightly better in 2, no real difference in 9. Similarity
to the reference therefore overstates the pose errors, but 90 images cannot exclude a small real loss. No mode changes.

**D-038 (2026-12-19) Rule for the one-pass test on new images, written before any were made.** This test judges modes by
the requested pose, not by similarity to the 28-step image. 240 requests: 40 object types used nowhere before, 6 random poses each
(`distill_data.py::make_fresh`). Candidates: `g0` (one-pass guidance in all six composition steps, the `g6h6` preset) and `g2` (two real
steps first). Each is compared directly with `fast` on the same seeds. 95 % intervals come from a bootstrap over objects, not images.

A candidate passes only if all hold:
1. Judge control (`fast` at the requested pose against two of its other poses): at least 80 % right, else the test does not count.
2. Pose: mean preference over `fast` minus 0.5 has its lower end above -0.05.
3. Defects: defect probability minus `fast` (Qwen3-VL-32B) has its upper end below +0.05.
4. Shuffled contact sheets of the images with the lowest pose preference and the highest defect scores show no new kind of damage.

The set is used once. If both pass, `g0` is preferred because it is faster.

Result (240 images, 40 objects, second RTX PRO 6000 machine): judge control 83.8 % of 480 pairs, so the test counts. **Neither candidate passes; no
mode changes.**

| system | s | flagged defects | pose preference over `fast`, minus 0.5 | defect probability minus `fast` | verdict |
|---|---|---|---|---|---|
| `fast` | 7.52 | 11.2 % | - | - | - |
| `g2` | 5.81 | 10.8 % | -0.016 [-0.037, +0.007] | -0.005 [-0.042, +0.032] | fails rule 4 |
| `g0` | 4.47 | 10.4 % | -0.023 [-0.058, +0.012] | +0.002 [-0.034, +0.039] | fails rule 2 (limit -0.050) |

Rule 4 for `g2`, looked at by an AI reviewer on shuffled sheets: its worst images (with some of `fast`'s mixed in), then every image flagged
in either mode. Splintered material (rocking chair, hard hat) and a second rear half on a cow appear only in `g2`; `fast` has its own failures
(torn dollhouse roof, mirrored ambulance). The flagged rates are level, so this rests on a few images and one viewer's judgement. No
contact sheets were made for `g0` because it had already failed. The set is now used up.

**Correction to D-036 (2026-12-19).** The `o3b` run was first recorded as about 3000 samples. That was its training time in seconds; it saw 604
samples (151 updates of 4). It is therefore a much shorter test than stated, and weaker evidence against regression training.

**D-039 (2026-12-19) Rule for the distribution-matching screen, written before the run.** `distill_dm.py` trains the one-pass LoRA on the
difference between the teacher and a critic that learns what the generator really produces. With an untrained critic this equals the
regression of D-036, so the method only helps if the critic learns something new. Training at 512 px (an hour of training at 1024 px gives only about
600 samples), checks at 1024 px.

1. Check 1, after the critic's warm-up: on 16 unseen requests its coarse prediction error is below the generator's own, 95 % interval
   above zero. Otherwise the run stops.
2. Check 2, after training: drift over steps 0-2 at least 10 % lower than at the start, or a mean requested-pose preference of at least
   +0.03 over the old LoRA on the 90 held-out requests; and at most 2 more images flagged with defects than the old LoRA.

Passing both only justifies a longer run. It changes no mode: the held-out set has been used for tuning.

Result: **check 1 failed, the run stopped itself before training the LoRA.** After 499 critic updates on 252 generator outputs (512 px), coarse
error of predicting 16 unseen outputs: generator 0.0428, critic 0.0406, gain 0.0022 [-0.0038, +0.0083]. The critic may have learned a
little at the two highest noise levels, but not measurably. Nothing was generated or judged, and no checkpoint exists.

Two things to keep:
- The teacher's CFG velocity predicts the generator's outputs much worse (0.149). Real CFG is a steering field, not the field of any
  output distribution, so teacher minus critic would mostly have contained that difference, not errors of the LoRA.
- Training at 512 px takes 0.45 s per sample for one forward and backward pass without a teacher.

**D-040 (2026-12-19) Rule for the 512 px regression run, written before it.** Same method as D-036 (`distill_online.py`, start `g6r64`), trained
at 512 px with the 1024 px noise levels, for 3000 s with 8 samples per update. D-036 saw only 604 samples; this should see several
thousand. Checks on the same 8 validation requests as D-036:

1. Drift at 1024 px over steps 0-2 ends at least 10 % below the start; otherwise no images are made. Drift more than 5 % above the start at
   half time stops the run.
2. On the 90 held-out requests: mean requested-pose preference over the old LoRA above zero, and at most 2 more images flagged with defects.

Passing both leads to one confirmation on new images against `fast`. Failing either ends the search for a faster trained
mode. No shipped mode changes here.

Result: **fails check 1; no images were made.** 3352 samples in 419 updates. Drift over steps 0-2 (start, end, change of the sum):

| measured at | start | end | change |
|---|---|---|---|
| 1024 px | .2489 / .2178 / .2119 | .2343 / .2271 / .2254 | +1.2 % |
| 512 px | .2649 / .2801 / .2697 | .2026 / .2027 / .2066 | -24.9 % |

The LoRA learned at 512 px, but this did not carry over: at 1024 px only step 0 improved and later steps got worse. Most of the 512 px gain
came in the first quarter, so part of it may only be a LoRA trained at 1024 px adapting to the smaller size.

This ends the search for a faster trained mode: one-pass guidance (D-034 to D-038), distribution matching (D-039) and more regression
(D-036, D-040) did not give a mode that passes. `fast` and `fast-max` stay. Not ruled out: a much longer regression run at 1024 px.

**D-041 (2026-12-20) Rule for the non-square check of `fast` and `fast-max`, written before the run.** `modal_apps/nonsquare.py`: 9 objects at
1344x768 and the same 9 at 880x1184, one random pose each, through `Engine(mode, warm_sizes=...)`, against `exact`. 18 images find
breakage tied to the shape, not small quality differences. A mode passes if:

1. every request works and returns the stock pipeline's size (about 1 MP, sides rounded to multiples of 32: 1344x768 stays, 880x1184
   becomes 896x1184), and after warm-up none is more than 10 % slower than on square inputs (7.52 / 6.46 s);
2. at most 2 more images than `exact` are flagged with defects;
3. looking at all 18 outputs next to `exact` shows no distortion, stretching or border damage tied to the shape.

The requested-pose preference against `exact` is reported, not used as a limit: with 18 images its interval is too wide.

Result: **both modes pass; nothing changes.** All 18 requests per mode ran after warm-up at the stock pipeline's size (1344x768,
896x1184).

| mode | landscape s | portrait s | flagged defects (of 18) |
|---|---|---|---|
| `exact` (reference, not warmed) | - | - | 1 |
| `fast` | 7.46-7.47 | 7.63-7.64 | 3 (limit: 3) |
| `fast-max` | 6.47-6.48 | 6.61-6.62 | 1 |

Portrait is 2 % slower (896x1184 = 1.01 MP; also 2 % more image tokens than 1024x1024). Warm-up for both sizes took 295 s (`fast`) and 185 s
(`fast-max`). By eye: no stretching, cropping or border damage in any of the 54 outputs, and the poses match `exact`. The flagged `fast`
images show small smears (coffee grinder, tractor edge). The requested-pose report did not run: its control needs several poses of
one object, and this set has one, a mistake in the job, not a result.
