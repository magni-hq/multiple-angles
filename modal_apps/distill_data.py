"""Training data for the few-step student (distill/).

  modal run modal_apps/distill_data.py::subjects                  # ~300 subject images (blank canvas -> base model)
  modal run modal_apps/distill_data.py::teacher --shards 12        # fal-preset (28 steps, CFG 4.5) trajectories

Teacher = this engine's `exact` mode (BF16 math) through engine/loop.py, recording the latents before steps
0, 4, ..., 24 and the final latents, plus the prompt embedding, condition-image latents and sigma schedule.
"""

import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import DATA, GPU, VOLUMES, Timer, hf_secret, sage, with_repo  # noqa: E402

app = modal.App("angles-distill-data")
image = with_repo(sage).add_local_dir(Path(__file__).resolve().parent.parent / "distill", "/root/repo/distill")
CAPTURE = (0, 4, 8, 12, 16, 20, 24, 28)
POSES_PER_SUBJECT = 6


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def make_subjects(start: int, end: int) -> dict:
    import math
    import os

    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline
    from PIL import Image
    sys.path.insert(0, "/root/repo")
    from bench.inputs import SIZE, canvas_prompt
    from distill.subjects import subjects
    from engine.ref import BASE_ID, LIGHTNING_ID
    t0 = time.time()
    pipe = QwenImageEditPlusPipeline.from_pretrained(BASE_ID, torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(LIGHTNING_ID, adapter_name="lightning",
                           weight_name="Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors")
    pipe.fuse_lora(lora_scale=1.0)
    pipe.unload_lora_weights()
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config({
        "base_image_seq_len": 256, "base_shift": math.log(3), "invert_sigmas": False, "max_image_seq_len": 8192,
        "max_shift": math.log(3), "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": None,
        "stochastic_sampling": False, "time_shift_type": "exponential", "use_beta_sigmas": False,
        "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False})
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    os.makedirs(f"{DATA}/distill/subjects", exist_ok=True)
    canvas = Image.new("RGB", (SIZE, SIZE), (235, 235, 235))
    for k, (name, desc) in enumerate(subjects()[start:end]):
        g = torch.Generator(device="cuda").manual_seed(5000 + start + k)
        img = pipe(image=[canvas], prompt=canvas_prompt(desc), negative_prompt=" ", true_cfg_scale=1.0,
                   guidance_scale=1.0, num_inference_steps=4, generator=g).images[0]
        img.save(f"{DATA}/distill/subjects/{name}.png")
    VOLUMES[DATA].commit()
    return {"n": end - start, "seconds": time.time() - t0}


def jobs() -> list[tuple]:
    import random
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from distill.subjects import subjects
    from engine.prompts import all_poses
    poses = all_poses()
    rng = random.Random(11)
    out = []
    for name, _ in subjects():
        for pose in rng.sample(poses, POSES_PER_SUBJECT):
            out.append((name, tuple(pose), rng.randrange(1 << 30)))
    return out


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=4 * 3600)
def teacher(shard: list) -> dict:
    import dataclasses
    import os

    import torch
    from PIL import Image
    sys.path.insert(0, "/root/repo")
    from engine import api, loop
    from engine.prompts import pose_prompt
    t0 = time.time()
    pre, cfg = api.MODES["exact"]
    api.MODES["exact-loop"] = (pre, dataclasses.replace(cfg, low_steps="0"))
    eng = api.Engine("exact-loop")
    os.makedirs(f"{DATA}/distill/teacher", exist_ok=True)
    done = 0
    for name, pose, seed in shard:
        path = f"{DATA}/distill/teacher/{name}_{pose[0]}_{pose[1]}_{pose[2]}.pt"
        if os.path.exists(path):
            continue
        img = Image.open(f"{DATA}/distill/subjects/{name}.png").convert("RGB")
        prompt = pose_prompt(*pose)
        out, rec = loop.generate(eng.pipe, eng.preset, img, prompt, seed, capture=CAPTURE)
        rec.update(subject=name, pose=list(pose), seed=seed, prompt=prompt)
        torch.save(rec, path)
        if done < 3:
            out.save(path.replace(".pt", ".png"))
        done += 1
        if done % 20 == 0:
            VOLUMES[DATA].commit()
    VOLUMES[DATA].commit()
    return {"done": done, "seconds": time.time() - t0}


@app.local_entrypoint()
def subjects(parts: int = 2):
    from distill.subjects import subjects as subj
    n = len(subj())
    cuts = [(i * n // parts, (i + 1) * n // parts) for i in range(parts)]
    with Timer():
        res = list(make_subjects.starmap(cuts))
    print(res)


@app.local_entrypoint()
def teacher_main(shards: int = 12, limit: int = 0):
    js = jobs()
    if limit:
        js = js[:limit]
    parts = [js[i::shards] for i in range(shards)]
    res = list(teacher.map(parts))
    print(res, len(js))
