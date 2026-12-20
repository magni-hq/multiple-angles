"""One-pass guidance LoRA trained against the live teacher (no recorded velocities).

The teacher of teacher step i is the same model with the LoRA switched off and real CFG 4.5 (two forwards), so every
sample can use fresh noise. Each trajectory starts from noise and walks steps 0, 1, 2 (sometimes on to 5). Most
trajectories advance with the student's own velocity: it is trained on the states it will really see, and the target
there is still the teacher's velocity, which corrects the drift. The loss adds the same error on 4x4-token averages:
that is the coarse layout, which decides the pose.

Training stops after `train_s` seconds, with a cosine learning rate over that time:
  modal run modal_apps/distill_online.py::train --tag o3b --init g6r64/step1500 --train-s 3000 --lr 3e-5 --accum 4
"""

import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU, VOLUMES, hf_secret, sage, with_repo  # noqa: E402
from distill_train import TARGETS  # noqa: E402

app = modal.App("angles-distill-online")
image = with_repo(sage).add_local_dir(Path(__file__).resolve().parent.parent / "distill", "/root/repo/distill")
N_STEPS = 6                    # composition steps of the hybrid sampler


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=6 * 3600)
def train(tag: str, init: str, train_s: float, rank: int = 128, lr: float = 1e-4, focus: int = 3, p_long: float = 0.25,
          p_own: float = 0.7, coarse: float = 1.0, poses: int = 4, n_val: int = 8, checks: int = 4,
          accum: int = 4, size: int = 1024, pass_drift: float = 0.1) -> dict:
    """init: LoRA directory under distill/ckpt to start from (smaller rank is embedded exactly).
    accum: trajectories walked side by side; one optimizer step per round, so its samples are independent.
    size: training resolution in px; noise levels and validation stay those of 1024 px (below 1024, drift is also
    measured at `size`, to tell "does not learn" from "does not carry over").
    pass_drift: if drift over the focus steps ends this much below the start, the file <tag>/passed is written."""
    import glob
    import json
    import math
    import os
    import random
    import shutil

    import numpy as np
    import torch
    from diffusers import QwenImageEditPlusPipeline
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
        CONDITION_IMAGE_SIZE, VAE_IMAGE_SIZE, calculate_dimensions, calculate_shift, retrieve_timesteps)
    from peft import LoraConfig
    from peft.tuners.tuners_utils import BaseTunerLayer
    from peft.utils import get_peft_model_state_dict
    from PIL import Image
    from safetensors.torch import load_file
    sys.path.insert(0, "/root/repo")
    from distill.subjects import subjects
    from engine import ref
    from engine.prompts import all_poses, pose_prompt

    t_start = time.time()
    preset = ref.PRESETS["fal"]
    pipe = ref.load(preset)
    tr, sf = pipe.transformer, pipe.vae_scale_factor
    c = tr.config.in_channels // 4
    rng = random.Random(1)

    held = [json.load(open(f)) for f in sorted(glob.glob(f"{DATA}/distill/heldout/*.json"))]
    held_subj = {r["subject"] for r in held}
    assert held_subj, "no held-out requests: cannot keep their subjects out of training"
    val_req = random.Random(0).sample(held, n_val)
    names = [n for n, _ in subjects() if n not in held_subj and os.path.exists(f"{DATA}/distill/subjects/{n}.png")]
    print(len(names), "training subjects,", len(held_subj), "held out", flush=True)
    assert len(names) > 200

    @torch.no_grad()
    def encode(name, prompts, px=1024):
        """Same conditioning as engine/loop.py: image latents, negative embedding, one embedding per prompt."""
        img = Image.open(f"{DATA}/distill/subjects/{name}.png").convert("RGB")
        cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, img.width / img.height)
        vw, vh = calculate_dimensions(VAE_IMAGE_SIZE * px * px // 1024 ** 2, img.width / img.height)
        cond = pipe.image_processor.resize(img, ch, cw)
        te = [[None if x is None else x.cpu() for x in pipe.encode_prompt(image=[cond], prompt=p, device="cuda")]
              for p in [" ", *prompts]]
        t = pipe.image_processor.preprocess(img, vh, vw).unsqueeze(2).to("cuda", torch.bfloat16)
        il = pipe._encode_vae_image(t, generator=None)
        hh, ww = il.shape[3:]
        H, W = 2 * (vh // (sf * 2)), 2 * (vw // (sf * 2))
        return {"il": pipe._pack_latents(il, 1, c, hh, ww).cpu(), "neg": te[0], "pos": te[1:], "H": H, "W": W,
                "shapes": [[(1, H // 2, W // 2), (1, hh // 2, ww // 2)]]}

    def noise(r, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        n = torch.randn((1, 1, c, r["H"], r["W"]), generator=g, device="cuda", dtype=torch.bfloat16)
        return pipe._pack_latents(n, 1, c, r["H"], r["W"])

    data = [encode(n, [pose_prompt(*p) for p in rng.sample(all_poses(), poses)], size) for n in names]
    vdata = [(encode(r["subject"], [r["prompt"]]), r["seed"]) for r in val_req]
    sdata = [(encode(r["subject"], [r["prompt"]], size), r["seed"]) for r in val_req] if size < 1024 else []
    sc = pipe.scheduler.config
    mu = calculate_shift(noise(vdata[0][0], 0).shape[1], sc.get("base_image_seq_len", 256),
                         sc.get("max_image_seq_len", 4096), sc.get("base_shift", 0.5), sc.get("max_shift", 1.15))
    retrieve_timesteps(pipe.scheduler, preset.steps, "cuda", sigmas=np.linspace(1.0, 1 / preset.steps, preset.steps), mu=mu)
    sg = [float(s) for s in pipe.scheduler.sigmas[:N_STEPS + 1]]
    print(f"conditioning ready {time.time() - t_start:.0f} s; sigmas {[round(s, 4) for s in sg]}", flush=True)
    pipe.text_encoder = pipe.vae = None
    torch.cuda.empty_cache()

    tr.set_attention_backend("_native_flash")
    if size > 512:
        tr.enable_gradient_checkpointing()
    tr.requires_grad_(False)
    tr.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=TARGETS))
    named = [(n, p) for n, p in tr.named_parameters() if "lora_" in n]
    sd = load_file(f"{DATA}/distill/ckpt/{init}/pytorch_lora_weights.safetensors")
    sd = {k.removeprefix("transformer."): v for k, v in sd.items()}
    with torch.no_grad():                       # [A0; random] and [B0, 0]: exactly the starting LoRA
        for n, p in named:
            w, p.data = sd.pop(n.replace(".default.", ".")), p.data.float()
            if "lora_A" in n:
                p[:w.shape[0]] = w.to(p)
            else:
                p.zero_()
                p[:, :w.shape[1]] = w.to(p)
            p.requires_grad_(True)
    assert not sd, f"unused LoRA weights: {list(sd)[:3]}"
    params = [p for _, p in named]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.99))
    layers = [m for m in tr.modules() if isinstance(m, BaseTunerLayer)]
    print("lora params (M):", round(sum(p.numel() for p in params) / 1e6, 1), "layers", len(layers), flush=True)

    def forward(r, x, i, emb):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pe, pm = (None if e is None else e.cuda() for e in emb)
            v = tr(hidden_states=torch.cat([x, r["il"].cuda()], 1), timestep=torch.tensor([sg[i]], device="cuda", dtype=x.dtype),
                   guidance=None, encoder_hidden_states=pe, encoder_hidden_states_mask=pm, img_shapes=r["shapes"],
                   attention_kwargs={}, return_dict=False)[0]
        return v[:, :x.size(1)]

    @torch.no_grad()
    def teacher(r, x, i, pos):
        for m in layers:
            m._disable_adapters = True
        v, nv = forward(r, x, i, pos), forward(r, x, i, r["neg"])
        for m in layers:
            m._disable_adapters = False
        comb = nv + preset.true_cfg * (v - nv)
        return (comb * (torch.norm(v, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))).float()

    def pooled(r, v):
        h, w = r["H"] // 2, r["W"] // 2
        return torch.nn.functional.avg_pool2d(v.view(1, h, w, -1).permute(0, 3, 1, 2), 4)

    def errors(r, v, vt):
        """relative squared error of the velocity, and of its 4x4-token averages"""
        v, (a, b) = v.float(), (pooled(r, v.float()), pooled(r, vt))
        return (v - vt).pow(2).mean() / vt.pow(2).mean(), (a - b).pow(2).mean() / b.pow(2).mean()

    def advance(x, v, i):
        return (x.float() + (sg[i + 1] - sg[i]) * v.float()).to(x.dtype)

    def trajectories(reqs):                     # teacher trajectories of the validation requests
        out = []
        for r, seed in reqs:
            x, xs, vs = noise(r, seed), [], []
            for i in range(N_STEPS):
                v = teacher(r, x, i, r["pos"][0])
                xs.append(x.cpu())
                vs.append(v.to(torch.bfloat16).cpu())
                x = advance(x, v, i)
            out.append((r, [*xs, x.cpu()], vs))
        return out
    vtraj, straj = trajectories(vdata), trajectories(sdata)

    @torch.no_grad()
    def val_on(vtraj):
        tr.eval()
        e, e4, drift = [0.0] * N_STEPS, [0.0] * N_STEPS, [0.0] * N_STEPS
        for r, xs, vs in vtraj:
            y = xs[0].cuda()
            for i in range(N_STEPS):
                a, b = errors(r, forward(r, xs[i].cuda(), i, r["pos"][0]), vs[i].cuda().float())
                e[i] += a.item() / n_val
                e4[i] += b.item() / n_val
                y = advance(y, forward(r, y, i, r["pos"][0]), i)          # the student alone, as at inference
                t, t0 = xs[i + 1].cuda().float(), xs[0].cuda().float()
                a, b = pooled(r, y.float() - t), pooled(r, t - t0)
                drift[i] += (a.norm() / b.norm()).item() / n_val
        tr.train()
        return {"rel_mse": [round(q, 4) for q in e], "coarse": [round(q, 4) for q in e4],
                "drift": [round(q, 4) for q in drift]}

    def val():
        return {**val_on(vtraj), **({f"drift_{size}": val_on(straj)["drift"]} if straj else {})}

    def save(name):
        out, tmp = f"{DATA}/distill/ckpt/{tag}/{name}", f"/tmp/{tag}_{name}"
        w = {k: v.to(torch.bfloat16) for k, v in get_peft_model_state_dict(tr).items()}
        QwenImageEditPlusPipeline.save_lora_weights(tmp, transformer_lora_layers=w)
        json.dump({"rank": rank, "step": n, "hist": hist}, open(f"{tmp}/meta.json", "w"))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.rmtree(out, ignore_errors=True)
        shutil.move(tmp, out)

    n, hist = 0, {"val": [(0, 0, val())], "train": []}
    print("val at start", hist["val"][0][2], flush=True)
    tr.train()
    t0, run, next_check, stopped = time.time(), [], 1, False
    norms, pool = [], [None] * accum
    while time.time() - t0 < train_s and not stopped:
        for k, p in enumerate(pool):
            if p is None or p["i"] == p["len"]:
                r = rng.choice(data)
                p = pool[k] = {"r": r, "pos": rng.choice(r["pos"]), "i": 0, "own": rng.random() < p_own,
                               "x": noise(r, rng.randrange(1 << 40) + (1 << 31)),             # never an evaluation seed
                               # first round: stagger, so one update mixes different steps
                               "len": k % focus + 1 if p is None else N_STEPS if rng.random() < p_long else focus}
            r, i = p["r"], p["i"]
            vt = teacher(r, p["x"], i, p["pos"])
            v = forward(r, p["x"], i, p["pos"])
            a, b = errors(r, v, vt)
            ((a + coarse * b) / accum).backward()
            run.append((i, a.item(), b.item()))
            p["x"], p["i"] = advance(p["x"], v.detach() if p["own"] else vt, i), i + 1
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        norms.append(gn.item())
        u = min(1.0, (time.time() - t0) / train_s)
        for grp in opt.param_groups:
            grp["lr"] = lr * min(1.0, (n + 1) / 20) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * u)))
        if torch.isfinite(gn):
            opt.step()
        opt.zero_grad(set_to_none=True)
        n += 1
        if len(run) >= 60:
            m = [[round(sum(q[j] for q in run if q[0] == i) / max(1, sum(q[0] == i for q in run)), 4) for i in range(focus)]
                 for j in (1, 2)]
            hist["train"].append((n, m))
            print(f"step {n} rel {m[0]} coarse {m[1]} {(time.time() - t0) / n:.2f} s/step "
                  f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB grad norm {sum(norms) / len(norms):.3f}", flush=True)
            run, norms = [], []
        if next_check < checks and time.time() - t0 > train_s * next_check / checks:
            v = val()
            hist["val"].append((n, round(time.time() - t0), v))
            print("val", n, v, flush=True)
            # clearly worse than the start after half the time: stop early (the learning rate still falls after this)
            stopped = next_check == checks // 2 and sum(v["drift"][:focus]) > 1.05 * sum(hist["val"][0][2]["drift"][:focus])
            if next_check == checks // 2:
                save("half")
            next_check += 1
    hist["val"].append((n, round(time.time() - t0), val()))
    print("val at end", n, hist["val"][-1][2], "stopped early" if stopped else "", flush=True)
    save("final")
    a, b = (sum(hist["val"][k][2]["drift"][:focus]) for k in (0, -1))
    if b <= (1 - pass_drift) * a:
        open(f"{DATA}/distill/ckpt/{tag}/passed", "w").close()
    return {"drift_change": b / a - 1, "samples": n * accum, "hist": hist, "steps": n, "stopped": stopped, "seconds": time.time() - t_start}
