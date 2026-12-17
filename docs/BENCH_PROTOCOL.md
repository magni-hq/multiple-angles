# Benchmark protocol (every system, ours and competitors)

* GPU: Modal `RTX-PRO-6000` (`modal_apps/common.py: GPU`), one GPU, one request at a time unless a row says otherwise.
* Inputs: `/data/inputs/<subject>.png` on the `angles-data` volume (1024x1024, `bench/inputs.py`).
* Standard set **std**: the first 6 subjects of `bench.inputs.SUBJECTS` x the first 4 poses of
  `engine.prompts.BENCH_POSES` = 24 images. Smoke set: 2 subjects x 3 poses.
* Seed for pose index k is k. Prompt = `engine.prompts.pose_prompt(*pose)`. Negative prompt `" "`.
* Presets (`engine/ref.py: PRESETS`): **fal** = 28 steps, true CFG 4.5, angles LoRA scale 1.0, default
  FlowMatch scheduler of the model; **lightning4** = 4 steps, CFG 1 (off), angles LoRA 1.0 + lightx2v
  `Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors` 1.0, Lightning scheduler.
* Output images: `/data/out/<system>_<preset>_<tag>/<subject>_<kk>.png` (kk = pose index, 2 digits), so
  `modal run modal_apps/baseline.py::gate --ref <dir> --cand <dir>` can score them against the reference.
  Reference dirs: `fal_std` (BF16 diffusers, fal preset), `lightning4_std`.
* Timing: end-to-end seconds per image, from request (PIL image + prompt in) to decoded image out, after at least
  2 warm-up requests (compile / autotune / graph capture excluded and reported separately as `warmup_s`).
  For servers, the client runs inside the same container and talks to localhost; report the median and p90.
* Result JSON via `common.write_result(name, payload)` with `env=remote_env()`, `git=git_state()`, config,
  every per-image time, median.
* Quality: report the gate output (`LPIPS`, `PSNR`, `DINO cos`) vs the matching reference dir.
* Use each competitor's best documented configuration for this model on this GPU (their recommended
  attention backend, compile flags, quantization), and also record the stock configuration. Any feature that
  changes the math (step caching, quantization) is a separate row and must report its quality.
