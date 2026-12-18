"""CUDA-graph probe: one warmed engine, the same requests with whole-transformer graphs on and off.

  modal run modal_apps/graph_probe.py --mode turbo
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU, VOLUMES, Timer, git_state, hf_secret, remote_env, sage, with_repo, write_result  # noqa: E402

app = modal.App("angles-graph-probe")
image = with_repo(sage)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def run(mode: str = "turbo", reps: int = 2) -> dict:
    import dataclasses
    import time

    import numpy as np
    import torch
    from PIL import Image
    sys.path.insert(0, "/root/repo")
    from engine import api
    from engine.prompts import BENCH_POSES
    pre, cfg = api.MODES[mode]
    api.MODES[mode + "-g"] = (pre, dataclasses.replace(cfg, cudagraph=True))
    t0 = time.perf_counter()
    eng = api.Engine(mode + "-g")
    print("load", round(eng.load_s, 1), "warm", round(eng.warm_s, 1), eng.warm_rounds, flush=True)
    gf = eng.pipe.transformer._angles_graphs
    print("graph stats after warm", gf.stats, "failed", len(gf.failed), flush=True)
    imgs = {s: Image.open(f"{DATA}/inputs/{s}.png").convert("RGB") for s in ("robot", "chair")}
    poses = BENCH_POSES[:6]
    res = {}
    outs = {}
    for on in (True, False, True):
        gf.enabled = on
        ts = []
        for r in range(reps):
            for s, im in imgs.items():
                for p in poses:
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    o = eng.generate(im, *p, seed=7)
                    torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t)
                    outs.setdefault((s, p), {})[on] = np.asarray(o, dtype=np.int16)
        res.setdefault("on" if on else "off", []).append({"median_s": round(float(np.median(ts)), 4),
                                                          "min_s": round(min(ts), 4), "max_s": round(max(ts), 4)})
        print("graphs", on, res, flush=True)
    diffs = [float(np.abs(v[True] - v[False]).max()) for v in outs.values()]
    mean_d = [float(np.abs(v[True] - v[False]).mean()) for v in outs.values()]
    return {"env": remote_env(), "mode": mode, "timing": res, "max_px_diff": max(diffs),
            "mean_px_diff": round(float(np.mean(mean_d)), 4), "graph_stats": gf.stats, "failed": len(gf.failed),
            "n_graphs": len(gf.entries), "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
            "warm_rounds": eng.warm_rounds, "total_s": round(time.perf_counter() - t0, 1)}


@app.local_entrypoint()
def main(mode: str = "turbo", reps: int = 2):
    with Timer() as t:
        r = run.remote(mode, reps)
    r["git"] = git_state()
    print(r)
    print(write_result(f"graphprobe_{mode}_RTXPRO6000", r))
