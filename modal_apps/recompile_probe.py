"""Log torch.compile recompiles / graph breaks for one fast-engine config over the benchmark poses.

  modal run modal_apps/recompile_probe.py --preset lightning4 --fast-cfg "...,early8=mlp_up.mlp_down"
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU, VOLUMES, Timer, hf_secret, sage, with_repo  # noqa: E402

app = modal.App("angles-recompile-probe")
image = with_repo(sage)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def run(preset: str, fast_cfg: str, rounds: int = 3) -> list:
    import time
    from dataclasses import fields

    import torch
    from PIL import Image
    sys.path.insert(0, "/root/repo")
    from engine import fast, ref
    from engine.prompts import BENCH_POSES, pose_prompt
    kw = {}
    for kv in filter(None, fast_cfg.split(",")):
        a, b = kv.split("=")
        typ = {f.name: f.type for f in fields(fast.FastCfg)}[a]
        kw[a] = (b not in ("0", "false", "")) if typ in (bool, "bool") else b
    p = ref.PRESETS[preset]
    pipe = fast.load(p, fast.FastCfg(**kw))
    img = Image.open(f"{DATA}/inputs/robot.png").convert("RGB")
    out = []
    for r in range(rounds):
        if r == rounds - 1:
            torch._logging.set_logs(recompiles=True, graph_breaks=True)
            print("==== logging on", flush=True)
        for k, pose in enumerate(BENCH_POSES):
            torch.cuda.synchronize()
            t = time.perf_counter()
            ref.generate(pipe, p, img, pose_prompt(*pose), seed=k)
            torch.cuda.synchronize()
            dt = round(time.perf_counter() - t, 3)
            out.append((r, k, dt))
            print("round", r, "pose", k, dt, flush=True)
    return out


@app.local_entrypoint()
def main(preset: str = "lightning4", fast_cfg: str = "", rounds: int = 3):
    with Timer() as t:
        r = run.remote(preset, fast_cfg, rounds)
    print(r)
