"""Shipped modes on landscape and portrait inputs, through engine/api.py.

`inputs` makes 9 photos in each size, `run` generates all 18 requests with one mode. `fast` and `fast-max` warm both
sizes first, as docs/results.md tells users to; `exact` is the quality reference and is not timed.

  modal run modal_apps/nonsquare.py::inputs
  modal run modal_apps/nonsquare.py::run --mode fast
"""

import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU, VOLUMES, hf_secret, remote_env, sage, with_repo  # noqa: E402

app = modal.App("angles-nonsquare")
image = with_repo(sage).add_local_dir(Path(__file__).resolve().parent.parent / "distill", "/root/repo/distill")
SIZES = {"nl": (1344, 768), "np": (880, 1184)}
OBJECTS = ["a red wooden toy train", "a silver coffee grinder", "a green tractor", "a brown leather boot", "a white horse",
           "a blue office chair", "a yellow motor scooter", "a brass table lamp", "a man in a gray suit, full body, standing"]


def requests() -> list[tuple]:
    """(subject, file name, pose, seed)"""
    import random
    sys.path.insert(0, "/root/repo")
    from engine.prompts import all_poses
    rng = random.Random(41)
    out = []
    for p in SIZES:
        for k, pose in enumerate(rng.sample(all_poses(), len(OBJECTS))):
            s = f"{p}{k}"
            out.append((s, f"{s}_{pose[0]}_{pose[1]}_{pose[2]}".replace(".", "p") + ".png", pose, rng.randrange(1 << 30)))
    return out


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def inputs() -> dict:
    import os
    from dataclasses import replace

    import torch
    from PIL import Image
    sys.path.insert(0, "/root/repo")
    from bench.inputs import canvas_prompt
    from engine import ref
    pipe = ref.load(replace(ref.PRESETS["lightning4"], lora_scale=0.0))      # plain model: no camera LoRA for the photos
    os.makedirs(f"{DATA}/out/nonsquare_input", exist_ok=True)
    sizes = {}
    for p, size in SIZES.items():
        for k, desc in enumerate(OBJECTS):
            g = torch.Generator(device="cuda").manual_seed(17000 + k)
            img = pipe(image=[Image.new("RGB", size, (235, 235, 235))], prompt=canvas_prompt(desc), negative_prompt=" ",
                       true_cfg_scale=1.0, guidance_scale=1.0, num_inference_steps=4, generator=g).images[0].resize(size)
            for d in ("distill/subjects", "out/nonsquare_input"):
                img.save(f"{DATA}/{d}/{p}{k}.png")
            sizes[f"{p}{k}"] = img.size
    return {"sizes": sizes}


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def run(mode: str, warm: bool = True) -> dict:
    import os

    import torch
    from PIL import Image
    sys.path.insert(0, "/root/repo")
    from engine.api import Engine
    eng = Engine(mode, warm_sizes=tuple(SIZES.values()), prewarm=warm)
    print(mode, "load", round(eng.load_s), "s, warm-up", round(eng.warm_s), "s", flush=True)
    odir = f"{DATA}/out/nonsquare_{mode}"
    os.makedirs(odir, exist_ok=True)
    rows = []
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import VAE_IMAGE_SIZE, calculate_dimensions
    for s, fname, pose, seed in requests():
        img = Image.open(f"{DATA}/distill/subjects/{s}.png").convert("RGB")
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = eng.generate(img, *pose, seed=seed)
        torch.cuda.synchronize()
        rows.append({"file": fname, "wall_s": round(time.perf_counter() - t, 3), "in": img.size, "out": out.size,
                     "expected": calculate_dimensions(VAE_IMAGE_SIZE, img.width / img.height)})
        out.save(f"{odir}/{fname}")
        print(rows[-1], flush=True)
    return {"env": remote_env(), "mode": mode, "load_s": eng.load_s, "warm_s": eng.warm_s, "rows": rows}
