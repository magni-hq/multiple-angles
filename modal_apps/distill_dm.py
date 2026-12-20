"""Distribution-matching training of the one-pass guidance LoRA: a small screening run with two stop checks.

Three LoRAs sit on the same base model: `gen` (the one-pass LoRA being trained), `jump` (the shipped 4-step jumps, frozen)
and `fake` (the critic). The critic learns, by ordinary flow matching on the generator's own finished latents, the velocity
field of what the generator really produces. The generator's velocity at step i is then moved along
v_teacher - v_critic, both taken at the state x_(i+1) it leads to: zero once the outputs are distributed like the teacher's.

With the critic at its start (a copy of `gen`) this is the same gradient as regression on the teacher (D-036). So check 1
asks whether the critic predicts unseen generator outputs better than `gen` itself; if not, there is nothing new to learn
from and the run stops. Training runs at `size` px (many more samples per hour); `val` measures drift at 1024 px.

  modal run modal_apps/distill_dm.py::train --tag dm1 --init g6r64/step1500 --jump h4r64/step3000 --finals-s 600 \
      --critic-s 900 --gen-s 1800
"""

import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU, VOLUMES, hf_secret, sage, with_repo  # noqa: E402

app = modal.App("angles-distill-dm")
image = with_repo(sage).add_local_dir(Path(__file__).resolve().parent.parent / "distill", "/root/repo/distill")
N_STEPS = 6                                             # composition steps of the hybrid sampler
JUMPS = (6, 8, 12, 16, 20, 24, 28)                      # teacher step indices of the h6j2.4.4.4.4.4 jumps


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def train(tag: str, init: str, jump: str, finals_s: float, critic_s: float, gen_s: float, size: int = 512,
          lr: float = 5e-5, critic_lr: float = 1e-4, accum: int = 4, n_gate: int = 16, n_val: int = 8) -> dict:
    import glob
    import json
    import os
    import random
    import shutil

    import numpy as np
    import torch
    from diffusers import QwenImageEditPlusPipeline
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
        CONDITION_IMAGE_SIZE, VAE_IMAGE_SIZE, calculate_dimensions, calculate_shift, retrieve_timesteps)
    from peft.tuners.tuners_utils import BaseTunerLayer
    from peft.utils import get_peft_model_state_dict
    from PIL import Image
    sys.path.insert(0, "/root/repo")
    from distill.subjects import subjects
    from engine import ref
    from engine.prompts import all_poses, pose_prompt

    t_start = time.time()
    preset = ref.PRESETS["fal"]
    pipe = ref.load(preset)
    tr, sf = pipe.transformer, pipe.vae_scale_factor
    c = tr.config.in_channels // 4
    rng = random.Random(2)
    held = [json.load(open(f)) for f in sorted(glob.glob(f"{DATA}/distill/heldout/*.json"))]
    held_subj = {r["subject"] for r in held}
    assert held_subj, "no held-out requests: cannot keep their subjects out of training"
    names = [n for n, _ in subjects() if n not in held_subj and os.path.exists(f"{DATA}/distill/subjects/{n}.png")]
    assert len(names) > 200

    @torch.no_grad()
    def encode(name, prompts, px):
        img = Image.open(f"{DATA}/distill/subjects/{name}.png").convert("RGB")
        cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, img.width / img.height)
        vw, vh = calculate_dimensions(px * px, img.width / img.height)
        cond = pipe.image_processor.resize(img, ch, cw)
        te = [[None if x is None else x.cpu() for x in pipe.encode_prompt(image=[cond], prompt=p, device="cuda")]
              for p in [" ", *prompts]]
        il = pipe._encode_vae_image(pipe.image_processor.preprocess(img, vh, vw).unsqueeze(2).to("cuda", torch.bfloat16),
                                    generator=None)
        hh, ww = il.shape[3:]
        H, W = 2 * (vh // (sf * 2)), 2 * (vw // (sf * 2))
        return {"il": pipe._pack_latents(il, 1, c, hh, ww).cpu(), "neg": te[0], "pos": te[1:], "H": H, "W": W,
                "shapes": [[(1, H // 2, W // 2), (1, hh // 2, ww // 2)]]}

    def noise(r, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        n = torch.randn((1, 1, c, r["H"], r["W"]), generator=g, device="cuda", dtype=torch.bfloat16)
        return pipe._pack_latents(n, 1, c, r["H"], r["W"])

    data = [encode(n, [pose_prompt(*p) for p in rng.sample(all_poses(), 3)], size) for n in names]
    gate_req = random.Random(5).sample(held, n_gate)
    gdata = [(encode(r["subject"], [r["prompt"]], size), r["seed"]) for r in gate_req]
    full = round(VAE_IMAGE_SIZE ** 0.5)
    vdata = [(encode(r["subject"], [r["prompt"]], full), r["seed"]) for r in random.Random(0).sample(held, n_val)]
    sc = pipe.scheduler.config                          # always the 1024 px schedule, also when training smaller
    mu = calculate_shift(noise(vdata[0][0], 0).shape[1], sc.get("base_image_seq_len", 256),
                         sc.get("max_image_seq_len", 4096), sc.get("base_shift", 0.5), sc.get("max_shift", 1.15))
    retrieve_timesteps(pipe.scheduler, preset.steps, "cuda", sigmas=np.linspace(1.0, 1 / preset.steps, preset.steps), mu=mu)
    sg = [float(s) for s in pipe.scheduler.sigmas]
    print(f"conditioning ready {time.time() - t_start:.0f} s", flush=True)
    pipe.text_encoder = None
    torch.cuda.empty_cache()

    tr.set_attention_backend("_native_flash")
    tr.requires_grad_(False)
    for a, d in (("gen", init), ("fake", init), ("jump", jump)):
        pipe.load_lora_weights(f"{DATA}/distill/ckpt/{d}", weight_name="pytorch_lora_weights.safetensors", adapter_name=a)
    params = {"gen": [], "fake": []}
    for n, p in tr.named_parameters():
        p.requires_grad_(False)
        for a, ps in params.items():
            if "lora_" in n and f".{a}." in n:
                p.data = p.data.float()
                ps.append(p)
    assert len(params["gen"]) == len(params["fake"]) > 1000, {k: len(v) for k, v in params.items()}
    layers = [m for m in tr.modules() if isinstance(m, BaseTunerLayer)]
    opts = {"gen": torch.optim.AdamW(params["gen"], lr=lr, weight_decay=0.0, betas=(0.5, 0.99)),
            "fake": torch.optim.AdamW(params["fake"], lr=critic_lr, weight_decay=0.0, betas=(0.9, 0.99))}

    def trainable(which):
        for a, ps in params.items():
            for p in ps:
                p.requires_grad_(a == which)

    def forward(which, r, x, s, emb, grad=False):
        """Velocity with one LoRA active (None: the plain teacher model)."""
        for m in layers:
            m._disable_adapters = which is None
            if which:
                m._active_adapter = [which]
        trainable(which if grad else None)
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
            pe, pm = (None if e is None else e.cuda() for e in emb)
            v = tr(hidden_states=torch.cat([x, r["il"].cuda()], 1), timestep=torch.tensor([s], device="cuda", dtype=x.dtype),
                   guidance=None, encoder_hidden_states=pe, encoder_hidden_states_mask=pm, img_shapes=r["shapes"],
                   attention_kwargs={}, return_dict=False)[0]
        return v[:, :x.size(1)].float()

    def teacher(r, x, s, pos):
        v, nv = forward(None, r, x, s, pos), forward(None, r, x, s, r["neg"])
        comb = nv + preset.true_cfg * (v - nv)
        return comb * (torch.norm(v, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))

    def pooled(r, v):
        h, w = r["H"] // 2, r["W"] // 2
        return torch.nn.functional.avg_pool2d(v.view(1, h, w, -1).permute(0, 3, 1, 2), 4)

    def errors(r, v, vt):
        a, b = pooled(r, v), pooled(r, vt)
        return (v - vt).pow(2).mean() / vt.pow(2).mean(), (a - b).pow(2).mean() / b.pow(2).mean()

    def advance(x, v, i, j):
        return (x.float() + (sg[j] - sg[i]) * v.detach()).to(torch.bfloat16)

    def finish(r, x, pos):
        """The shipped jumps from the state after the composition steps to the final latents."""
        for i, j in zip(JUMPS, JUMPS[1:]):
            x = advance(x, forward("jump", r, x, sg[i], pos), i, j)
        return x

    def final_of(r, pos, seed):
        x = noise(r, seed)
        for i in range(N_STEPS):
            x = advance(x, forward("gen", r, x, sg[i], pos), i, i + 1)
        return finish(r, x, pos)

    def renoise(x0, s, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        eps = torch.randn(x0.shape, generator=g, device="cuda")
        x0 = x0.cuda().float()
        return ((1 - s) * x0 + s * eps).to(torch.bfloat16), eps - x0

    def opt_step(a):
        gn = torch.nn.utils.clip_grad_norm_(params[a], 1.0)
        if torch.isfinite(gn):
            opts[a].step()
        opts[a].zero_grad(set_to_none=True)

    def critic_step():
        tot = 0.0
        for _ in range(accum):
            r, pos, x0 = buf[rng.randrange(len(buf))]
            s = sg[rng.randrange(1, N_STEPS + 1)]
            x, v = renoise(x0, s, rng.randrange(1 << 40))
            a, b = errors(r, forward("fake", r, x, s, pos, grad=True), v)
            ((a + b) / accum).backward()
            tot += b.item() / accum
        opt_step("fake")
        return tot

    def gate():
        """Coarse error of predicting unseen generator outputs, per request: gen - critic (> 0: the critic knows more)."""
        rows, size_ratio = [], []
        for k, ((r, _), x0) in enumerate(zip(gdata, gate_finals)):
            row = []
            for i in range(1, N_STEPS + 1):
                x, v = renoise(x0, sg[i], 777 + 10 * k + i)
                vg, vf = (forward(a, r, x, sg[i], r["pos"][0]) for a in ("gen", "fake"))
                vt = teacher(r, x, sg[i], r["pos"][0])
                eg, ef, et = (errors(r, f, v)[1].item() for f in (vg, vf, vt))
                row.append((eg, ef, et))
                size_ratio.append(((pooled(r, vf - vg)).norm() / pooled(r, vt - vg).norm()).item())
            rows.append(row)
        m = np.array(rows)                                                          # request, step, (gen, critic, teacher)
        d = (m[:, :, 0] - m[:, :, 1]).mean(1)
        bs = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
        return {"gain": float(d.mean()), "ci95": [float(q) for q in np.quantile(bs, [.025, .975])],
                "coarse_error_gen_critic_teacher": m.mean((0, 1)).tolist(), "per_step": m.mean(0).tolist(),
                "critic_move_vs_teacher_gap": float(np.mean(size_ratio))}

    def val():
        """Drift of the generator alone against teacher trajectories at 1024 px, as in distill_online.py."""
        drift = [0.0] * N_STEPS
        for r, xs in vtraj:
            y = xs[0].cuda()
            for i in range(N_STEPS):
                y = advance(y, forward("gen", r, y, sg[i], r["pos"][0]), i, i + 1)
                t, t0 = xs[i + 1].cuda().float(), xs[0].cuda().float()
                drift[i] += (pooled(r, y.float() - t).norm() / pooled(r, t - t0).norm()).item() / n_val
        return [round(q, 4) for q in drift]

    def save_images(name, finals):
        os.makedirs(f"{DATA}/out/{tag}_{name}", exist_ok=True)
        vae = pipe.vae
        for k, ((r, _), x0) in enumerate(list(zip(gdata, finals))[:8]):
            lat = pipe._unpack_latents(x0.cuda(), r["H"] * sf, r["W"] * sf, sf).to(vae.dtype)
            mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(lat)
            std = torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(lat)
            with torch.no_grad():
                img = vae.decode(lat * std + mean, return_dict=False)[0][:, :, 0]
            pipe.image_processor.postprocess(img, output_type="pil")[0].save(
                f"{DATA}/out/{tag}_{name}/{gate_req[k]['subject']}_{k}.png")

    # wiring check before anything expensive: each LoRA trains alone, also with other forwards before its backward pass
    (r, seed), other = gdata[0], {"gen": "fake", "fake": "gen"}
    for a, b in other.items():
        v = forward(a, r, noise(r, seed), sg[1], r["pos"][0], grad=True)
        forward(b, r, noise(r, seed), sg[1], r["pos"][0])
        teacher(r, noise(r, seed), sg[1], r["pos"][0])
        trainable(a)
        v.pow(2).mean().backward()
        got = sum(p.grad is not None for p in params[a]) / len(params[a])      # the last block's text outputs are unused
        assert got > 0.9 and all(p.grad is None for p in params[b]), (a, got)
        opts[a].zero_grad(set_to_none=True)
    print(f"wiring ok {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)

    vtraj = []
    for r, seed in vdata:
        xs = [noise(r, seed)]
        for i in range(N_STEPS):
            xs.append(advance(xs[-1], teacher(r, xs[-1], sg[i], r["pos"][0]), i, i + 1))
        vtraj.append((r, [x.cpu() for x in xs]))
    out = {"drift_start": val(), "stopped": ""}
    print("drift at start", out["drift_start"], f"{time.time() - t_start:.0f} s", flush=True)

    gate_finals = [final_of(r, r["pos"][0], seed).cpu() for r, seed in gdata]
    save_images("start", gate_finals)

    def new_final():
        r = rng.choice(data)
        pos = rng.choice(r["pos"])
        return r, pos, final_of(r, pos, rng.randrange(1 << 40) + (1 << 31)).cpu()
    t0, buf = time.time(), []
    while time.time() - t0 < finals_s:
        buf.append(new_final())
    print(len(buf), "generator outputs", f"{(time.time() - t0) / len(buf):.2f} s each", flush=True)

    t0, n, run = time.time(), 0, []
    while time.time() - t0 < critic_s:
        run.append(critic_step())
        n += 1
        if n % 25 == 0:
            print(f"critic {n} coarse {sum(run) / len(run):.4f} {(time.time() - t0) / n:.2f} s/step "
                  f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
            run = []
    out.update(finals=len(buf), critic_steps=n, gate=gate())
    print("check 1", out["gate"], flush=True)
    if out["gate"]["ci95"][0] <= 0:
        out["stopped"] = "check 1: the critic knows nothing the generator does not"
        print(out["stopped"], flush=True)
        return {**out, "seconds": time.time() - t_start}

    t0, n, hist, run = time.time(), 0, [], []
    pool = [None] * accum
    while time.time() - t0 < gen_s:
        for k, p in enumerate(pool):
            if p is None or p["i"] == N_STEPS:
                if p is not None:                       # finished: its output refreshes the critic's data
                    buf[rng.randrange(len(buf))] = (p["r"], p["pos"], finish(p["r"], p["x"], p["pos"]).cpu())
                r = rng.choice(data)
                p = pool[k] = {"r": r, "pos": rng.choice(r["pos"]), "i": 0, "x": noise(r, rng.randrange(1 << 40) + (1 << 31))}
                for _ in range(k if n == 0 else 0):     # first round: stagger, so one update mixes different steps
                    p["x"] = advance(p["x"], forward("gen", r, p["x"], sg[p["i"]], p["pos"]), p["i"], p["i"] + 1)
                    p["i"] += 1
            r, i, x, pos = p["r"], p["i"], p["x"], p["pos"]
            v = forward("gen", r, x, sg[i], pos, grad=True)
            nxt = advance(x, v, i, i + 1)
            vt = teacher(r, nxt, sg[i + 1], pos)
            d = vt - forward("fake", r, nxt, sg[i + 1], pos)
            trainable("gen")                            # the critic's forward switched it off; gradients need it on
            goal = (v + d).detach()
            e = (v - goal).pow(2).mean() / vt.pow(2).mean()
            e4 = pooled(r, v - goal).pow(2).mean() / pooled(r, vt).pow(2).mean()
            ((e + e4) / accum).backward()
            run.append((i, e4.item()))
            p["x"], p["i"] = nxt, i + 1
        u = min(1.0, (time.time() - t0) / gen_s)
        for g in opts["gen"].param_groups:
            g["lr"] = lr * min(1.0, (n + 1) / 10) * (1 - 0.9 * u)
        opt_step("gen")
        critic_step()
        critic_step()
        n += 1
        if n % 10 == 0:
            m = [round(sum(b for a, b in run if a == i) / max(1, sum(a == i for a, _ in run)), 4) for i in range(N_STEPS)]
            hist.append((n, m))
            print(f"gen {n} gap {m} {(time.time() - t0) / n:.2f} s/round", flush=True)
            run = []
    out.update(gen_rounds=n, gen_samples=n * accum, hist=hist, drift_end=val())
    print("drift at end", out["drift_end"], flush=True)
    save_images("end", [final_of(r, r["pos"][0], seed) for r, seed in gdata[:8]])
    dst, tmp = f"{DATA}/distill/ckpt/{tag}/final", f"/tmp/{tag}"
    w = {k: v.to(torch.bfloat16) for k, v in get_peft_model_state_dict(tr, adapter_name="gen").items()}
    QwenImageEditPlusPipeline.save_lora_weights(tmp, transformer_lora_layers=w)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.move(tmp, dst)
    return {**out, "seconds": time.time() - t_start}
