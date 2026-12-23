# Results in full

Every measurement behind the README, with its conditions and caveats. The rules for all systems are in
[BENCH_PROTOCOL.md](BENCH_PROTOCOL.md).

There are two presets, and they are different settings of the model: `fal` (28 steps with guidance, the defaults of fal's hosted
endpoint) and `lightning4` (4 steps with the Lightning LoRA, no guidance). Each table below stays inside one preset, and each
preset has its own reference images. A time from one should not be compared with a time from the other.

The input pictures in the benchmark and training sets are AI-generated. The base model drew them from a blank canvas with fixed seeds
(`bench/inputs.py`), so the speed and quality tables do not come from real photos. The 96-angle runs were done on real photos
([where they come from](photos.md)) and on three of the generated pictures.

## All 96 angles of one picture

`turbo-max` (`lightning4` preset), all 96 poses one after the other on one RTX PRO 6000. Real photos first, then the generated pictures
(1024x1024, seed 0):

| input | 96 images | median per image | slowest image | start-up before that | result |
|---|---:|---:|---:|---:|---|
| car, 1248x832, seed 0 | 121.7 s | 1.27 s | 1.27 s | 224 s | [json](../results/20261222-211133_all_angles_belair_turbo-max_RTXPRO6000.json) |
| car, 1248x832, seed 1 | 120.5 s | 1.25 s | 1.27 s | 206 s | [json](../results/20261222-211048_all_angles_belair_turbo-max_RTXPRO6000.json) |
| astronaut, 1024x1024, seed 0 | 121.3 s | 1.26 s | 1.28 s | 217 s | [json](../results/20261222-211138_all_angles_astronaut_turbo-max_RTXPRO6000.json) |
| astronaut, 1024x1024, seed 1 | 121.5 s | 1.27 s | 1.28 s | 254 s | [json](../results/20261222-211144_all_angles_astronaut_turbo-max_RTXPRO6000.json) |
| old sneakers, 1024x1024, seed 0 | 120.8 s | 1.26 s | 1.27 s | 224 s | [json](../results/20261222-211136_all_angles_boots_turbo-max_RTXPRO6000.json) |
| old sneakers, 1024x1024, seed 1 | 120.6 s | 1.26 s | 1.26 s | 233 s | [json](../results/20261222-211115_all_angles_boots_turbo-max_RTXPRO6000.json) |
| dog, 1248x832, seed 0 | 120.3 s | 1.25 s | 1.26 s | 234 s | [json](../results/20261222-211130_all_angles_dog_turbo-max_RTXPRO6000.json) |
| dog, 1248x832, seed 1 | 120.7 s | 1.26 s | 1.26 s | 221 s | [json](../results/20261222-211045_all_angles_dog_turbo-max_RTXPRO6000.json) |
| robot | 122.0 s | 1.27 s | 1.28 s | 220 s | [json](../results/20261222-205425_all_angles_robot_turbo-max_RTXPRO6000.json) |
| sneaker | 120.2 s | 1.25 s | 1.27 s | 240 s | [json](../results/20261222-205427_all_angles_sneaker_turbo-max_RTXPRO6000.json) |
| car | 120.9 s | 1.26 s | 1.26 s | 243 s | [json](../results/20261222-205429_all_angles_car_turbo-max_RTXPRO6000.json) |

* The time runs from the first request to the last finished image. The input is already decoded, the images stay in memory, and saving
  them comes afterwards.
* Start-up is separate and not included. It loads the model, compiles it and warms up every prompt length, once per process.
* Every row is one run in its own container (`modal_apps/all_angles.py`).

What goes wrong, from looking through the 288 images of the three generated pictures (there is no result file for this):

* The input shows one sneaker, and 6 of its 12 front views show a pair.
* Several views of the sneaker carry invented lettering, mostly on the sole at the back, and it differs from view to view.
* A few views face the wrong way, for example the right side view of the sneaker at eye level in the wide shot, which is mirrored.
* One close-up of the robot from below puts it on top of a second machine that is not in the input.
* The background and small details change from view to view, because every image is generated on its own.

The 72-image comparison below does not show these. It asks whether an image matches the stock 4-step output for the same request, and
its defect judge flagged no Lightning image.

## Head-to-head on one RTX PRO 6000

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

![speed vs quality, 72-image set](frontier.png)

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
reference (+0.05 to +0.07 mean defect probability). If that matters more than speed, use `exact`. Pose
and LPIPS do not show this damage: on those two the previous `fast` looked the same as vLLM-Omni + cache-dit before defects had
been tested. On defects the two are within noise of each other as well.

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

All rows, smaller sets, failed attempts and per-row JSON paths: [`COMPETITORS.md`](COMPETITORS.md),
[`CHANGELOG.md`](../CHANGELOG.md). Hosted APIs publish 12-35 s per image for this model (WaveSpeed ~15 s,
SGLang's own B200 cookbook 35 s); we did not call hosted APIs.

## Serving and start-up

`modal_apps/serve.py` wraps `Engine` in a Modal class (one RTX PRO 6000 per container, one POST endpoint; not deployed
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
6.47-6.62 s, no shape-related damage next to `exact` ([D-041](DECISIONS.md)).

## What was not tested

* Restoring from a memory snapshot was measured for `turbo` only, not for `fast` and `fast-max`.
* Non-square inputs were checked on `fast` and `fast-max` only (18 images per mode, enough to find breakage tied to the shape, not small
  quality differences).
* No GPU other than the RTX PRO 6000 Blackwell (Server Edition, 600 W) was measured.
* Hosted APIs were not called.
* Three attempts at a faster trained mode did not pass the rules set for them beforehand (D-034 to D-040 in
  [DECISIONS.md](DECISIONS.md)). A much longer regression run at 1024 px is the one variant not ruled out.
