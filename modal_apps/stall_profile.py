"""Find the turbo-mode stall (D-011): warmed turbo engine, profile each of N requests (CPU + CUDA) and diff the ops of
the slowest request against the median one.

  modal run modal_apps/stall_profile.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU, VOLUMES, Timer, git_state, hf_secret, remote_env, sage, with_repo, write_result  # noqa: E402

app = modal.App("angles-stall-profile")
image = with_repo(sage)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def run(n: int = 8) -> dict:
    import time

    import torch
    from PIL import Image
    from torch.profiler import ProfilerActivity, profile
    sys.path.insert(0, "/root/repo")
    from engine.api import Engine
    from engine.prompts import BENCH_POSES
    eng = Engine("turbo")
    print("warm_lengths", getattr(eng, "warm_lengths", None), "rounds", getattr(eng, "warm_rounds", None), flush=True)
    imgs = [Image.open(f"{DATA}/inputs/{s}.png").convert("RGB") for s in ("robot", "chair")]
    recs = []
    for i in range(n):
        pose = BENCH_POSES[i % len(BENCH_POSES)]
        from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import CONDITION_IMAGE_SIZE, calculate_dimensions
        from engine.prompts import pose_prompt
        im = imgs[i % 2]
        cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, im.size[0] / im.size[1])
        with torch.no_grad():
            L = eng.pipe.encode_prompt(image=[eng.pipe.image_processor.resize(im, ch, cw)], prompt=pose_prompt(*pose),
                                       device="cuda")[0].shape[1]
        print("request", i, "encoded_len", L, flush=True)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            torch.cuda.synchronize()
            t = time.perf_counter()
            eng.generate(imgs[i % 2], *pose, seed=i)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t
        ka = {e.key: (e.self_cpu_time_total, e.self_device_time_total, e.count) for e in prof.key_averages()}
        recs.append((dt, ka, pose))
        print(i, pose, round(dt, 3), flush=True)
    order = sorted(range(n), key=lambda j: recs[j][0])
    slow, med = recs[order[-1]], recs[order[n // 2]]
    diffs = []
    for k in set(slow[1]) | set(med[1]):
        a, b = slow[1].get(k, (0, 0, 0)), med[1].get(k, (0, 0, 0))
        diffs.append((a[0] - b[0], a[1] - b[1], a[2] - b[2], k))
    top_cpu = sorted(diffs, reverse=True)[:25]
    top_gpu = sorted(diffs, key=lambda x: -x[1])[:15]
    out = {"env": remote_env(), "times": [round(r[0], 3) for r in recs], "slow_pose": slow[2],
           "top_cpu_us_diff": [(round(c), round(g), cnt, k[:120]) for c, g, cnt, k in top_cpu],
           "top_gpu_us_diff": [(round(c), round(g), cnt, k[:120]) for c, g, cnt, k in top_gpu]}
    for row in out["top_cpu_us_diff"]:
        print("cpu", row, flush=True)
    for row in out["top_gpu_us_diff"]:
        print("gpu", row, flush=True)
    return out


@app.local_entrypoint()
def main(n: int = 8):
    with Timer() as t:
        r = run.remote(n)
    r["git"] = git_state()
    print(write_result("stallprofile_turbo_RTXPRO6000", r))
