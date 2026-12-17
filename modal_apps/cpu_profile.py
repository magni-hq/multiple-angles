"""Where do the ~60 ms outside the GPU stages of a turbo request go? Wall-clock instrumentation of the pipeline's CPU-side
steps (VL processor, image preprocessing, postprocessing, scheduler setup) around a warmed turbo engine.

  modal run modal_apps/cpu_profile.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU, VOLUMES, Timer, git_state, hf_secret, remote_env, sage, with_repo, write_result  # noqa: E402

app = modal.App("angles-cpu-profile")
image = with_repo(sage)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def run() -> dict:
    import time
    from collections import defaultdict

    import torch
    from PIL import Image
    sys.path.insert(0, "/root/repo")
    from engine.api import Engine
    from engine.prompts import pose_prompt
    eng = Engine("turbo", prewarm=False)
    pipe = eng.pipe
    acc = defaultdict(list)

    def wrap(obj, name, key):
        import functools
        orig = getattr(obj, name)

        @functools.wraps(orig)                # keep the signature (diffusers inspects set_timesteps)
        def w(*a, **k):
            torch.cuda.synchronize()
            t = time.perf_counter()
            r = orig(*a, **k)
            torch.cuda.synchronize()
            acc[key].append((time.perf_counter() - t) * 1000)
            return r
        setattr(obj, name, w)

    wrap(pipe, "encode_prompt", "encode_prompt(total)")
    wrap(pipe.processor, "__call__", "vl_processor")
    wrap(pipe.image_processor, "preprocess", "image_preprocess")
    wrap(pipe.image_processor, "postprocess", "image_postprocess")
    wrap(pipe.image_processor, "resize", "image_resize")
    wrap(pipe, "prepare_latents", "prepare_latents(incl vae enc)")
    wrap(pipe.scheduler, "set_timesteps", "scheduler.set_timesteps")
    wrap(pipe.scheduler, "step", "scheduler.step")
    img = Image.open(f"{DATA}/inputs/robot.png").convert("RGB")
    for _ in range(3):
        eng.generate(img, 90, 0, 1.0, seed=0)
    acc.clear()
    walls = []
    for _ in range(5):
        torch.cuda.synchronize()
        t = time.perf_counter()
        eng.generate(img, 90, 0, 1.0, seed=0)
        torch.cuda.synchronize()
        walls.append((time.perf_counter() - t) * 1000)
    out = {"env": remote_env(), "wall_ms": [round(w, 1) for w in walls],
           "per_call_ms": {k: round(sum(v) / 5, 2) for k, v in acc.items()}, "calls": {k: len(v) // 5 for k, v in acc.items()}}
    print(out["wall_ms"], out["per_call_ms"], flush=True)
    return out


@app.local_entrypoint()
def main():
    with Timer() as t:
        r = run.remote()
    r["git"] = git_state()
    print(write_result("cpuprofile_turbo_RTXPRO6000", r))
