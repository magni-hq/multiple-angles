"""Reference (stock diffusers, BF16, LoRA fused) timing on one RTX PRO 6000.

  modal run modal_apps/baseline.py::download          # weights into the HF cache volume (CPU)
  modal run modal_apps/baseline.py::inputs            # benchmark input images (base model, no LoRA)
  modal run modal_apps/baseline.py::main --preset fal --n-inputs 2 --n-poses 3 --tag smoke
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU, VOLUMES, Timer, base, sage, git_state, hf_secret, remote_env, with_repo, write_result  # noqa: E402

app = modal.App("angles-baseline")
image = with_repo(base)
sage_image = with_repo(sage)


@app.function(image=image, volumes=VOLUMES, secrets=[hf_secret], timeout=3600, cpu=4, memory=8192)
def fetch() -> dict:
    sys.path.insert(0, "/root/repo")
    from huggingface_hub import list_repo_files, snapshot_download

    from engine.ref import BASE_ID, LIGHTNING_ID, LORA_ID, LORA_REV
    snapshot_download(BASE_ID)
    snapshot_download(LORA_ID, revision=LORA_REV, allow_patterns=["*.safetensors"])
    light = list_repo_files(LIGHTNING_ID)
    snapshot_download(LIGHTNING_ID, allow_patterns=["*4steps*bf16*.safetensors"])
    VOLUMES["/hf"].commit()
    return {"lightning_files": light}


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def make_inputs() -> list[str]:
    sys.path.insert(0, "/root/repo")
    import os

    import torch
    from diffusers import QwenImageEditPlusPipeline
    from PIL import Image

    from bench.inputs import CFG, SIZE, STEPS, SUBJECTS, canvas_prompt
    from engine.ref import BASE_ID
    pipe = QwenImageEditPlusPipeline.from_pretrained(BASE_ID, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    os.makedirs(f"{DATA}/inputs", exist_ok=True)
    canvas = Image.new("RGB", (SIZE, SIZE), (235, 235, 235))
    done = []
    for i, (name, desc) in enumerate(SUBJECTS):
        g = torch.Generator(device="cuda").manual_seed(1000 + i)
        img = pipe(image=[canvas], prompt=canvas_prompt(desc), negative_prompt=" ", true_cfg_scale=CFG,
                   guidance_scale=1.0, num_inference_steps=STEPS, generator=g).images[0]
        img.save(f"{DATA}/inputs/{name}.png")
        done.append(name)
    VOLUMES[DATA].commit()
    return done


def _bench(preset: str = "fal", n_inputs: int = 2, n_poses: int = 3, tag: str = "", engine: str = "ref",
          fast_cfg: str = "") -> dict:
    sys.path.insert(0, "/root/repo")
    import os
    import time

    import torch
    from PIL import Image

    from bench.inputs import SUBJECTS
    from engine import ref
    from engine.prompts import BENCH_POSES, pose_prompt
    p = ref.PRESETS[preset]
    out = {"env": remote_env(), "preset": preset, "engine": engine}
    t0 = time.perf_counter()
    if engine == "fast":
        from dataclasses import asdict, fields

        from engine import fast
        kw = {}
        for kv in filter(None, fast_cfg.split(",")):
            a, b = kv.split("=")
            typ = {f.name: f.type for f in fields(fast.FastCfg)}[a]
            kw[a] = (b not in ("0", "false", "")) if typ in (bool, "bool") else b
        cfg = fast.FastCfg(**kw)
        out["fast_cfg"] = asdict(cfg)
        pipe = fast.load(p, cfg)
    else:
        pipe = ref.load(p)
    out["load_s"] = round(time.perf_counter() - t0, 1)
    out["peak_mem_gb_after_load"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    timer = ref.StageTimer(pipe)
    odir = f"{DATA}/out/{'' if engine == 'ref' else engine + '_'}{preset}{('_' + tag) if tag else ''}"
    os.makedirs(odir, exist_ok=True)
    subj = [s for s, _ in SUBJECTS[:n_inputs]]
    imgs = {s: Image.open(f"{DATA}/inputs/{s}.png").convert("RGB") for s in subj}
    # Warm-up (not timed): first call pays cuBLAS heuristics / allocator growth.
    out["warmup"] = []
    # Compiled graphs are specialised per text length (pose phrases tokenize to different lengths); a server
    # pre-warms every length of the 96-pose grammar once at start-up, so the bench warms every pose it times.
    # two full rounds for compiled engines: guards on the per-step precision flag do not always yield every
    # (length x precision) variant in one pass (D-016)
    warm = [BENCH_POSES[0]] + (2 * list(BENCH_POSES[:n_poses]) if engine == "fast" else [])
    for pose in warm:
        _, w = ref.timed_generate(pipe, timer, p, imgs[subj[0]], pose_prompt(*pose), seed=0)
        out["warmup"].append(w["wall_s"])
    if "gcfreeze" in tag:                  # move warm-up objects out of GC generations (serving practice)
        import gc
        gc.collect()
        gc.freeze()
    runs = []
    for s in subj:
        for k, pose in enumerate(BENCH_POSES[:n_poses]):
            prompt = pose_prompt(*pose)
            img, r = ref.timed_generate(pipe, timer, p, imgs[s], prompt, seed=k)
            img.save(f"{odir}/{s}_{k:02d}.png")
            r.update(subject=s, pose=pose, prompt=prompt, seed=k, size=list(img.size))
            runs.append(r)
            print(f"{s} {prompt}: {r['wall_s']:.2f}s  transformer mean {r['stages']['transformer']['mean_ms']} ms")
    VOLUMES[DATA].commit()
    out["runs"] = runs
    out["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    walls = sorted(r["wall_s"] for r in runs)
    out["median_wall_s"] = walls[len(walls) // 2]
    out["out_dir"] = odir
    return out


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def bench(*a, **k) -> dict:
    return _bench(*a, **k)


@app.function(image=sage_image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def bench_sage(*a, **k) -> dict:
    return _bench(*a, **k)


@app.function(image=image, gpu="L40S", volumes=VOLUMES, timeout=1800)
def quality(ref_dir: str, cand_dir: str) -> dict:
    sys.path.insert(0, "/root/repo")
    from bench.quality import compare
    return compare(ref_dir, cand_dir)


@app.local_entrypoint()
def main(preset: str = "fal", n_inputs: int = 2, n_poses: int = 3, tag: str = "", engine: str = "ref",
         fast_cfg: str = "", ref_dir: str = ""):
    with Timer() as t:
        fn = bench_sage if "sage" in fast_cfg else bench
        r = fn.remote(preset, n_inputs, n_poses, tag, engine, fast_cfg)
        if ref_dir:
            r["quality"] = quality.remote(f"{DATA}/out/{ref_dir}", r["out_dir"])
            print("quality:", r["quality"]["summary"])
    r["git"] = git_state()
    name = f"{engine}_{preset}_RTXPRO6000" + (f"_{tag}" if tag else "")
    print("median wall s:", r["median_wall_s"], "->", write_result(name, r))


@app.local_entrypoint()
def download():
    with Timer() as t:
        print(fetch.remote())


@app.local_entrypoint()
def inputs():
    with Timer() as t:
        print(make_inputs.remote())


@app.local_entrypoint()
def gate(ref: str, cand: str):
    """Score /data/out/<cand> against /data/out/<ref> (D-003 quality gate)."""
    with Timer() as t:
        q = quality.remote(f"{DATA}/out/{ref}", f"{DATA}/out/{cand}")
    print(q["summary"])
    print(write_result(f"gate_{cand}_vs_{ref}", {"ref": ref, "cand": cand, **q, "git": git_state()}))
