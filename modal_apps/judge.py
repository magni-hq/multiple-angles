"""Pose-agreement judge runs (bench/pose_judge.py) on Modal.

  modal run modal_apps/judge.py::controls --ref fal_x72 --rerun vllmomni_fal_best_x72
  modal run modal_apps/judge.py::score --ref fal_x72 --cands a,b,c
  modal run modal_apps/judge.py::defects --cands fal_x72,a,b,c
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU, VOLUMES, Timer, base, git_state, hf_secret, with_repo, write_result  # noqa: E402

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
    if mode == "azimuth":
        from engine.prompts import BENCH_POSES
        out = {}
        for c in other.split(","):
            r = pj.azimuth_accuracy(j, f"{DATA}/inputs", f"{DATA}/out/{c}", BENCH_POSES)
            out[c] = r
            print(c, {k: v for k, v in r.items() if k != "rows"}, flush=True)
        return out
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


@app.local_entrypoint()
def azimuth(cands: str):
    with Timer() as t:
        r = run.remote("azimuth", "", cands)
    for c, v in r.items():
        print(c, {k: x for k, x in v.items() if k != "rows"})
    print(write_result("judge_azimuth", {"results": r, "git": git_state()}))


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def run_big(cands: str) -> dict:
    sys.path.insert(0, "/root/repo")
    from bench import pose_judge as pj
    from engine.prompts import BENCH_POSES
    j = pj.Judge(models=("Qwen/Qwen3-VL-32B-Instruct",))
    VOLUMES["/hf"].commit()
    out = {}
    for c in cands.split(","):
        r = pj.azimuth_accuracy(j, f"{DATA}/inputs", f"{DATA}/out/{c}", BENCH_POSES)
        out[c] = r
        print(c, {k: v for k, v in r.items() if k != "rows"}, flush=True)
    return out


@app.local_entrypoint()
def azimuth_big(cands: str):
    with Timer() as t:
        r = run_big.remote(cands)
    for c, v in r.items():
        print(c, {k: x for k, x in v.items() if k != "rows"})
    print(write_result("judge_azimuth32b", {"results": r, "git": git_state()}))


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def run_defects(cands: str, model: str) -> dict:
    sys.path.insert(0, "/root/repo")
    from bench import pose_judge as pj
    j = pj.Judge(models=(model,))
    VOLUMES["/hf"].commit()
    return {c: pj.defects(j, f"{DATA}/out/{c}") for c in cands.split(",")}


@app.local_entrypoint()
def defects(cands: str, model: str = "Qwen/Qwen3-VL-32B-Instruct"):
    """Visible smears / ghosting / broken geometry per image; include the reference dir as the control."""
    with Timer() as t:
        r = run_defects.remote(cands, model)
    for c, v in r.items():
        print(c, {k: x for k, x in v.items() if k != "rows"})
    print(write_result("judge_defects", {"results": r, "git": git_state()}))


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def run_requested(ref: str, cands: str, n_control: int = 0, model: str = "Qwen/Qwen3-VL-32B-Instruct") -> dict:
    """Which output shows the requested pose better: the candidate or the reference? (held-out set file names)"""
    sys.path.insert(0, "/root/repo")
    from bench import pose_judge as pj
    r = pj.requested_pose(pj.Judge(models=(model,)), f"{DATA}/distill/subjects", f"{DATA}/out/{ref}",
                          [f"{DATA}/out/{c}" for c in cands.split(",")], n_control)
    print({k: v for k, v in r.items() if k not in ("control", "cands")}, flush=True)
    return r
