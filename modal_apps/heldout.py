"""Held-out check for the distilled / hybrid modes: the 15 subjects distill_train.py never trains on (90 subject-pose
pairs), against the 28-step `exact` teacher outputs of the same seeds. Configurations are tuned on the 72-image
benchmark set; this set is only used to confirm the chosen ones.

  modal run modal_apps/heldout.py::refs
  modal run modal_apps/heldout.py::main --preset hybrid-h4r64-step3000-h4 --tag k5s --fast-cfg "..."
  modal run modal_apps/judge.py::score --ref heldout_ref --cands heldout_<tag>
  --split fresh: 240 requests for 40 further unseen objects, no references (distill_data.py::make_fresh)
  --split confirm: the 144 confirmation requests (objects in neither the training nor the benchmark categories)
"""

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU, VOLUMES, Timer, git_state, hf_secret, remote_env, sage, with_repo, write_result  # noqa: E402

app = modal.App("angles-heldout")
image = with_repo(sage)


def records() -> list[str]:
    """Same split as distill_train.py: every 20th subject."""
    import glob
    import os
    files = sorted(glob.glob(f"{DATA}/distill/teacher/*.pt"))
    subj = sorted({os.path.basename(f).split("_")[0] for f in files})
    held = set(subj[::20])
    return [f for f in files if os.path.basename(f).split("_")[0] in held]


def requests(split: str) -> list[tuple[dict, str]]:
    """(request record, output file name) of the held-out split or of the confirmation set (distill_data.py::confirm)."""
    import glob
    import json
    js = sorted(glob.glob(f"{DATA}/distill/{split}/*.json"))        # held-out split: only on machines without the .pt records
    if js:
        return [(json.load(open(f)), f"{Path(f).stem}.png") for f in js]
    import torch
    return [(torch.load(f, weights_only=False), name_of(f)) for f in records()]


def name_of(f: str) -> str:
    return Path(f).name[:-3].replace(".", "p") + ".png"


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def make_refs() -> int:
    """Decode the recorded final teacher latents."""
    import os

    import torch
    from diffusers import QwenImageEditPlusPipeline
    sys.path.insert(0, "/root/repo")
    from engine.ref import BASE_ID
    pipe = QwenImageEditPlusPipeline.from_pretrained(BASE_ID, transformer=None, text_encoder=None,
                                                     torch_dtype=torch.bfloat16)
    vae = pipe.vae.to("cuda")
    os.makedirs(f"{DATA}/out/heldout_ref", exist_ok=True)
    fs = records()
    z = vae.config.z_dim
    with torch.no_grad():
        for f in fs:
            r = torch.load(f, weights_only=False)
            lat = pipe._unpack_latents(r["states"][28].cuda(), 1024, 1024, pipe.vae_scale_factor).to(vae.dtype)
            mean = torch.tensor(vae.config.latents_mean).view(1, z, 1, 1, 1).to(lat)
            inv = 1.0 / torch.tensor(vae.config.latents_std).view(1, z, 1, 1, 1).to(lat)
            img = vae.decode(lat / inv + mean, return_dict=False)[0][:, :, 0]
            pipe.image_processor.postprocess(img, output_type="pil")[0].save(f"{DATA}/out/heldout_ref/{name_of(f)}")
    VOLUMES[DATA].commit()
    return len(fs)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=2 * 3600)
def run(preset: str, tag: str, fast_cfg: str, split: str = "heldout") -> dict:
    import os
    import time
    from dataclasses import fields

    import torch
    from PIL import Image
    sys.path.insert(0, "/root/repo")
    from bench.quality import compare
    from engine import fast, ref
    kw = {}
    for kv in filter(None, fast_cfg.split(",")):
        a, b = kv.split("=")
        typ = {f.name: f.type for f in fields(fast.FastCfg)}[a]
        kw[a] = (b not in ("0", "false", "")) if typ in (bool, "bool") else b
    p = ref.preset(preset)
    pipe = fast.load(p, fast.FastCfg(**kw))
    odir = f"{DATA}/out/{split}_{tag}"
    os.makedirs(odir, exist_ok=True)
    walls = []
    for r, fname in requests(split):
        img = Image.open(f"{DATA}/distill/subjects/{r['subject']}.png").convert("RGB")
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = ref.generate(pipe, p, img, r["prompt"], r["seed"])
        torch.cuda.synchronize()
        walls.append(round(time.perf_counter() - t, 3))
        out.save(f"{odir}/{fname}")
    VOLUMES[DATA].commit()
    rdir = f"{DATA}/out/{split}_ref"
    del pipe
    torch.cuda.empty_cache()
    return {"env": remote_env(), "preset": preset, "fast_cfg": fast_cfg, "walls": walls, "out_dir": odir,
            "median_wall_s": sorted(walls)[len(walls) // 2], "quality": compare(rdir, odir) if os.path.isdir(rdir) else None}


@app.local_entrypoint()
def refs():
    with Timer() as t:
        print(make_refs.remote())


@app.local_entrypoint()
def main(preset: str, tag: str, fast_cfg: str, split: str = "heldout"):
    with Timer() as t:
        r = run.remote(preset, tag, fast_cfg, split)
    r["git"] = git_state()
    print("median", r["median_wall_s"], r["quality"]["summary"], write_result(f"{split}_{tag}_RTXPRO6000", r))
