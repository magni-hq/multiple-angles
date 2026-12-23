"""All 96 camera poses of one photo, back to back on one warmed RTX PRO 6000: the total time and every image.

  modal run modal_apps/all_angles.py --subjects robot,sneaker,car --mode turbo-max --out outputs/all_angles

Each subject runs in its own container. `wall_s` is the time from the first request to the last finished image (the photo is
already decoded, images stay in memory; JPEG encoding happens afterwards). Start-up and warm-up are reported separately.
"""

import io
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import GPU, VOLUMES, git_state, hf_secret, remote_env, sage, with_repo, write_result  # noqa: E402

app = modal.App("angles-all-96")
image = with_repo(sage)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=1800)
def sweep(png: bytes, mode: str, seed: int) -> dict:
    import time

    import torch
    from PIL import Image
    sys.path.insert(0, "/root/repo")
    from engine.api import Engine
    from engine.prompts import all_poses
    t_start = time.perf_counter()
    photo = Image.open(io.BytesIO(png)).convert("RGB")
    eng = Engine(mode, warm_sizes=(photo.size,))      # warm at the photo's own shape
    outs, secs = [], []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for pose in all_poses():
        t = time.perf_counter()
        outs.append(eng.generate(photo, *pose, seed))
        secs.append(round(time.perf_counter() - t, 4))
    wall = time.perf_counter() - t0
    jpgs = []
    for im in outs:
        b = io.BytesIO()
        im.save(b, format="JPEG", quality=93)
        jpgs.append(b.getvalue())
    return {"wall_s": round(wall, 2), "seconds": secs, "poses": all_poses(), "size": outs[0].size, "jpgs": jpgs,
            "ready_s": round(t0 - t_start, 1), "env": remote_env(), "container_s": time.perf_counter() - t_start}


@app.local_entrypoint()
def main(subjects: str = "robot,sneaker,car", mode: str = "turbo-max", seed: int = 0, out: str = "outputs/all_angles"):
    vol = modal.Volume.from_name("angles-data")
    names = subjects.split(",")
    calls = [(n, sweep.spawn(b"".join(vol.read_file(f"inputs/{n}.png")), mode, seed)) for n in names]
    for n, call in calls:
        r = call.get()
        d = Path(out) / f"{n}_{mode}_s{seed}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "input.png").write_bytes(b"".join(vol.read_file(f"inputs/{n}.png")))
        for (az, el, dist), j in zip(r["poses"], r.pop("jpgs")):
            (d / f"az{az:03d}_el{el:+03d}_d{dist}.jpg").write_bytes(j)
        s = sorted(r["seconds"])
        print(f"{n}: {len(s)} images {r['size']} in {r['wall_s']} s; per image median {s[len(s) // 2]} max {s[-1]}")
        print(write_result(f"all_angles_{n}_{mode}_RTXPRO6000", {"subject": n, "mode": mode, "seed": seed, **r, "git": git_state()}))
