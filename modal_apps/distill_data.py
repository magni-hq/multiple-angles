"""Training data for the few-step student (distill/).

  modal run modal_apps/distill_data.py::subjects                  # ~300 subject images (blank canvas -> base model)
  modal run modal_apps/distill_data.py::teacher --shards 12        # fal-preset (28 steps, CFG 4.5) trajectories
  modal run --detach modal_apps/distill_data.py::early --n 900     # latents before steps 5, 6, 7, resumed from the saved step 4
  modal run --detach modal_apps/distill_data.py::guided --n 400    # CFG velocities of teacher steps 0-5 (one-pass guidance)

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
def make_subjects(start: int, end: int, split: str = "train") -> dict:
    import math
    import os

    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline
    from PIL import Image
    sys.path.insert(0, "/root/repo")
    from bench.inputs import SIZE, canvas_prompt
    from distill.subjects import confirm_subjects, fresh_subjects, subjects
    from engine.ref import BASE_ID, LIGHTNING_ID
    names, seed0 = {"train": (subjects, 5000), "confirm": (confirm_subjects, 9000), "fresh": (fresh_subjects, 13000)}[split]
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
    for k, (name, desc) in enumerate(names()[start:end]):
        g = torch.Generator(device="cuda").manual_seed(seed0 + start + k)
        img = pipe(image=[canvas], prompt=canvas_prompt(desc), negative_prompt=" ", true_cfg_scale=1.0,
                   guidance_scale=1.0, num_inference_steps=4, generator=g).images[0]
        img.save(f"{DATA}/distill/subjects/{name}.png")
    VOLUMES[DATA].commit()
    return {"n": end - start, "seconds": time.time() - t0}


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def make_fresh(poses_per_subject: int = 6) -> dict:
    """The `fresh` split: new subject images and random pose requests; no 28-step references."""
    import json
    import os
    import random
    import shutil
    sys.path.insert(0, "/root/repo")
    from distill.subjects import fresh_subjects
    from engine.prompts import all_poses, pose_prompt
    subj = fresh_subjects()
    r = make_subjects.local(0, len(subj), "fresh")
    rng = random.Random(31)
    rdir, keep = f"{DATA}/distill/fresh", f"{DATA}/out/fresh_input"
    os.makedirs(rdir, exist_ok=True)
    os.makedirs(keep, exist_ok=True)
    for name, _ in subj:
        shutil.copy(f"{DATA}/distill/subjects/{name}.png", keep)
        for p in rng.sample(all_poses(), poses_per_subject):
            with open(f"{rdir}/{name}_{p[0]}_{p[1]}_{p[2]}".replace(".", "p") + ".json", "w") as f:
                json.dump({"subject": name, "pose": list(p), "seed": rng.randrange(1 << 30), "prompt": pose_prompt(*p)}, f)
    return {**r, "requests": len(os.listdir(rdir))}


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def confirm_refs(shard: list) -> dict:
    """28-step `exact` outputs for the confirmation set (images + request records, no trajectories)."""
    import json
    import os

    from PIL import Image
    sys.path.insert(0, "/root/repo")
    from engine import api
    from engine.prompts import pose_prompt
    t0 = time.time()
    VOLUMES[DATA].reload()
    eng = api.Engine("exact")
    odir, rdir = f"{DATA}/out/confirm_ref", f"{DATA}/distill/confirm"
    os.makedirs(odir, exist_ok=True)
    os.makedirs(rdir, exist_ok=True)
    for name, pose, seed in shard:
        stem = f"{name}_{pose[0]}_{pose[1]}_{pose[2]}".replace(".", "p")
        img = Image.open(f"{DATA}/distill/subjects/{name}.png").convert("RGB")
        eng.generate(img, *pose, seed=seed).save(f"{odir}/{stem}.png")
        with open(f"{rdir}/{stem}.json", "w") as f:
            json.dump({"subject": name, "pose": list(pose), "seed": seed, "prompt": pose_prompt(*pose)}, f)
    VOLUMES[DATA].commit()
    return {"done": len(shard), "seconds": time.time() - t0}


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


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=4 * 3600, retries=1)
def early_steps(shard: int, shards: int, n: int) -> dict:
    """Teacher steps 4-7 rerun from the recorded step-4 latents: adds the latents before steps 5, 6, 7 (distill/early/).
    Its own step-8 latents are
    kept too, as the target of the jumps that end there (kernel rounding makes them differ slightly from the record)."""
    import os

    import torch
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import CONDITION_IMAGE_SIZE, calculate_dimensions
    from PIL import Image
    sys.path.insert(0, "/root/repo")
    from distill.split import split_files
    from engine import api
    t0 = time.time()
    tr_files, va_files = split_files(f"{DATA}/distill/teacher")
    files = (va_files[:12] + tr_files[:n])[shard::shards]
    eng = api.Engine("exact", prewarm=False)
    pipe, g = eng.pipe, eng.preset.true_cfg
    os.makedirs(f"{DATA}/distill/early", exist_ok=True)
    errs = []
    for k, f in enumerate(files):
        path = f"{DATA}/distill/early/{os.path.basename(f)}"
        if os.path.exists(path):
            continue
        r = torch.load(f, weights_only=False)
        img = Image.open(f"{DATA}/distill/subjects/{r['subject']}.png").convert("RGB")
        cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, img.width / img.height)
        cond, out, sg = pipe.image_processor.resize(img, ch, cw), {}, r["sigmas"].cuda()
        with torch.no_grad():
            ne, nm = pipe.encode_prompt(image=[cond], prompt=" ", device="cuda")
            x, il, pe = r["states"][4].cuda(), r["img_lat"].cuda(), r["pe"].cuda()
            for i in range(4, 8):
                kw = dict(hidden_states=torch.cat([x, il], 1), timestep=sg[i].expand(1).to(x.dtype), guidance=None,
                          img_shapes=r["shapes"], attention_kwargs={}, return_dict=False)
                v = pipe.transformer(encoder_hidden_states=pe, encoder_hidden_states_mask=None, **kw)[0]
                v = v[:, :x.size(1)].clone()
                nv = pipe.transformer(encoder_hidden_states=ne, encoder_hidden_states_mask=nm, **kw)[0][:, :x.size(1)]
                comb = nv + g * (v - nv)
                v = comb * (torch.norm(v, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))
                x = (x.float() + (sg[i + 1] - sg[i]) * v.float()).to(x.dtype)
                out[i + 1] = x.cpu()
        x8 = r["states"][8].float()
        move = (x8 - r["states"][4].float()).norm()
        errs.append(((out[8].float() - x8).norm() / move).item())
        torch.save(out, path + ".tmp")
        os.replace(path + ".tmp", path)
        if len(errs) % 25 == 0:
            VOLUMES[DATA].commit()
            print(shard, k, "median rel. error at step 8", sorted(errs)[len(errs) // 2], round(time.time() - t0), "s", flush=True)
    VOLUMES[DATA].commit()
    return {"done": len(errs), "err_median": sorted(errs)[len(errs) // 2] if errs else None,
            "err_max": max(errs, default=None), "seconds": time.time() - t0}


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=4 * 3600, retries=1)
def guided_steps(shard: int, shards: int, n: int, n_steps: int = 6) -> dict:
    """Teacher steps 0 .. n_steps-1 rerun from the recorded noise: the latents before each step and the combined CFG
    velocity itself (distill/guided/). Velocities are recorded, not differenced from latents: bf16 latents one step
    apart differ by so little that their rounding alone is 1-6 % relative error on the difference."""
    import os

    import torch
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import CONDITION_IMAGE_SIZE, calculate_dimensions
    from PIL import Image
    sys.path.insert(0, "/root/repo")
    from distill.split import split_files
    from engine import api
    t0 = time.time()
    tr_files, va_files = split_files(f"{DATA}/distill/teacher")
    files = (va_files[:12] + tr_files[:n])[shard::shards]
    eng = api.Engine("exact", prewarm=False)
    pipe, g = eng.pipe, eng.preset.true_cfg
    os.makedirs(f"{DATA}/distill/guided", exist_ok=True)
    errs = []
    for k, f in enumerate(files):
        path = f"{DATA}/distill/guided/{os.path.basename(f)}"
        if os.path.exists(path):
            continue
        r = torch.load(f, weights_only=False)
        img = Image.open(f"{DATA}/distill/subjects/{r['subject']}.png").convert("RGB")
        cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, img.width / img.height)
        cond, sg, xs, vs = pipe.image_processor.resize(img, ch, cw), r["sigmas"].cuda(), {}, {}
        with torch.no_grad():
            ne, nm = pipe.encode_prompt(image=[cond], prompt=" ", device="cuda")
            x, il, pe = r["states"][0].cuda(), r["img_lat"].cuda(), r["pe"].cuda()
            for i in range(n_steps):
                if i == 4:
                    ref4 = r["states"][4].float()
                    errs.append(((x.cpu().float() - ref4).norm() / (ref4 - r["states"][0].float()).norm()).item())
                kw = dict(hidden_states=torch.cat([x, il], 1), timestep=sg[i].expand(1).to(x.dtype), guidance=None,
                          img_shapes=r["shapes"], attention_kwargs={}, return_dict=False)
                v = pipe.transformer(encoder_hidden_states=pe, encoder_hidden_states_mask=None, **kw)[0]
                v = v[:, :x.size(1)].clone()
                nv = pipe.transformer(encoder_hidden_states=ne, encoder_hidden_states_mask=nm, **kw)[0][:, :x.size(1)]
                comb = nv + g * (v - nv)
                v = comb * (torch.norm(v, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))
                xs[i], vs[i] = x.cpu(), v.to(torch.bfloat16).cpu()
                x = (x.float() + (sg[i + 1] - sg[i]) * v.float()).to(x.dtype)
        torch.save({"x": xs, "v": vs}, path + ".tmp")
        os.replace(path + ".tmp", path)
        if len(errs) % 25 == 0 or len(errs) == 3:
            VOLUMES[DATA].commit()
            print(shard, k, "median rel. error at step 4", sorted(errs)[len(errs) // 2], round(time.time() - t0), "s", flush=True)
    VOLUMES[DATA].commit()
    return {"done": len(errs), "err_median": sorted(errs)[len(errs) // 2] if errs else None,
            "err_max": max(errs, default=None), "seconds": time.time() - t0}


@app.local_entrypoint()
def guided(n: int = 400, shards: int = 2):
    res = list(guided_steps.starmap([(i, shards, n) for i in range(shards)]))
    print(res)


@app.local_entrypoint()
def early(n: int = 900, shards: int = 3):
    res = list(early_steps.starmap([(i, shards, n) for i in range(shards)]))
    print(res)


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


@app.local_entrypoint()
def confirm(shards: int = 4, poses_per_subject: int = 3):
    """Build the confirmation set: new subject images, then their 28-step reference outputs."""
    import random

    from distill.subjects import confirm_subjects
    from engine.prompts import all_poses
    subj = confirm_subjects()
    r = make_subjects.remote(0, len(subj), "confirm")
    rng = random.Random(23)
    js = [(name, tuple(p), rng.randrange(1 << 30)) for name, _ in subj
          for p in rng.sample(all_poses(), poses_per_subject)]
    res = list(confirm_refs.map([js[i::shards] for i in range(shards)]))
    print(res, len(js))
