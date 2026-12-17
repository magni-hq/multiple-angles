"""Pose-agreement judge runs (bench/pose_judge.py) on Modal.

  modal run modal_apps/judge.py::controls --ref fal_x72 --rerun vllmomni_fal_best_x72
  modal run modal_apps/judge.py::score --ref fal_x72 --cands a,b,c
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, VOLUMES, Timer, base, git_state, hf_secret, with_repo, write_result  # noqa: E402

app = modal.App("angles-judge")
image = with_repo(base.pip_install("qwen-vl-utils"))


@app.function(image=image, gpu="L40S", volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def run(mode: str, ref: str, other: str) -> dict:
    sys.path.insert(0, "/root/repo")
    from bench import pose_judge as pj
    j = pj.Judge()
    VOLUMES["/hf"].commit()
    if mode == "controls":
        return pj.controls(j, f"{DATA}/out/{ref}", f"{DATA}/out/{other}")
    out = {}
    for c in other.split(","):
        r = pj.score_dirs(j, f"{DATA}/out/{ref}", f"{DATA}/out/{c}")
        out[c] = r
        print(c, {k: v for k, v in r.items() if k != "rows"}, flush=True)
    return out


@app.local_entrypoint()
def controls(ref: str, rerun: str):
    with Timer() as t:
        r = run.remote("controls", ref, rerun)
    print({k: v for k, v in r.items() if not k.endswith("_p")})
    print(write_result(f"judgecontrols_{ref}", {**r, "ref": ref, "rerun": rerun, "git": git_state()}))


@app.local_entrypoint()
def score(ref: str, cands: str):
    with Timer() as t:
        r = run.remote("score", ref, cands)
    for c, v in r.items():
        print(c, {k: x for k, x in v.items() if k != "rows"})
    print(write_result(f"judge_{ref}", {"ref": ref, "results": r, "git": git_state()}))
