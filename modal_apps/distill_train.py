"""Train the few-step student: a LoRA on the fal-preset model (base + angles LoRA, fused) that jumps 4 teacher steps
at a time without CFG (7 steps instead of 28 x 2 forwards).

Data: modal_apps/distill_data.py teacher trajectories (latents before teacher steps 0, 4, ..., 24 and the final
latents of the 28-step, CFG-4.5 fal-preset run). For student step k the target velocity is the straight line between
the teacher's latents at steps 4k and 4k+4: v* = (x_{4k+4} - x_{4k}) / (sigma_{4k+4} - sigma_{4k}).

The first jump (pure noise -> composition) does not learn this way: the map is deterministic but so sensitive to the
noise that the regression averages over poses (blended views). The later jumps are easy (< 1 % relative error), so the
LoRA is trained with --first-jump 1 and used by the hybrid sampler (engine/loop.py), which runs the composition steps
with the real teacher.

  modal run --detach modal_apps/distill_train.py --steps 3000 --tag h4r64 --first-jump 1 --init-from s7r64
  (the same command resumes a stopped run)

--mixed trains the jumps the hybrid schedules really start with (4->6, 5->8, 6->8; intermediate latents from
distill_data.py::early) plus the 4-step jumps from step 8 on. The model only sees the start noise level, so every start
step has exactly one jump size. It starts from the weights of --init-from with a new optimizer and schedule:

  modal run --detach modal_apps/distill_train.py --steps 1500 --tag m4r64 --mixed --init-from h4r64

--guided trains a different LoRA: the CFG velocity of one composition step (teacher steps 0-5) from a single forward,
i.e. guidance distillation without skipping steps (data: distill_data.py::guided). Merged into the BF16 copies:

  modal run --detach modal_apps/distill_train.py --steps 1500 --tag g6r64 --guided --init-from h4r64
"""

import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU, VOLUMES, hf_secret, sage, with_repo  # noqa: E402

app = modal.App("angles-distill-train")
image = with_repo(sage).add_local_dir(Path(__file__).resolve().parent.parent / "distill", "/root/repo/distill")
JUMP = 4
K_WEIGHTS = (3, 2, 1, 1, 1, 1, 1)
MIXED = {(4, 6): 2, (5, 8): 2, (6, 8): 2, (8, 12): 1, (12, 16): 1, (16, 20): 1, (20, 24): 1, (24, 28): 1}
GUIDED_STEPS = 6
TARGETS = ["to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj", "to_out.0", "to_add_out",
           "img_mlp.net.0.proj", "img_mlp.net.2", "txt_mlp.net.0.proj", "txt_mlp.net.2"]


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=24 * 3600, memory=65536,
              retries=2)                     # a retry resumes from the last saved state
def train(steps: int = 6000, rank: int = 64, lr: float = 1e-4, tag: str = "s7r64", val_every: int = 500,
          save_every: int = 1000, state_every: int = 200,
          first_jump: int = 0, init_from: str = "", mixed: bool = False, guided: bool = False) -> dict:
    import json
    import math
    import os
    import random

    import torch
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    sys.path.insert(0, "/root/repo")
    from diffusers import QwenImageEditPlusPipeline
    from engine import ref

    t_start = time.time()
    pipe = ref.load(ref.PRESETS["fal"])
    tr = pipe.transformer
    pipe.text_encoder.to("cpu")
    pipe.vae.to("cpu")
    torch.cuda.empty_cache()
    tr.set_attention_backend("_native_flash")
    tr.enable_gradient_checkpointing()
    tr.requires_grad_(False)
    tr.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=TARGETS))
    params = [p for n, p in tr.named_parameters() if "lora_" in n]
    for p in params:
        p.data = p.data.float()
        p.requires_grad_(True)
    print("lora params (M):", round(sum(p.numel() for p in params) / 1e6, 1), flush=True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.99))
    # hybrid student (first_jump > 0: the teacher runs the composition jumps): cosine decay over the continued run
    def lr_at(s):
        up = min(1.0, (s + 1) / 200)
        return up * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))) if first_jump or mixed or guided else up
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    from distill.split import split_files
    tr_files, va_files = split_files(f"{DATA}/distill/teacher")
    early = f"{DATA}/distill/{'guided' if guided else 'early'}"
    if mixed or guided:
        have = set(os.listdir(early))
        tr_files = [f for f in tr_files if os.path.basename(f) in have]
    rng = random.Random(0)

    def load_rec(f):
        r = torch.load(f, weights_only=False)
        if guided:
            r.update(torch.load(f"{early}/{os.path.basename(f)}", weights_only=False), states=None)
        if mixed:
            e = torch.load(f"{early}/{os.path.basename(f)}", weights_only=False)
            r["end8"] = e.pop(8)                       # same rerun as the latents before steps 5-7
            r["states"].update(e)
        return r
    # records load at ~1.3 s each from the volume: validation set first, the rest on a background thread while
    # training samples from whatever has arrived
    import threading
    data = {}
    for f in va_files[:12]:
        data[f] = load_rec(f)
    loaded_tr = []

    def loader():
        for f in tr_files:
            data[f] = load_rec(f)
            loaded_tr.append(f)
    threading.Thread(target=loader, daemon=True).start()
    while len(loaded_tr) < 50:
        time.sleep(1)
    print(f"{len(tr_files)} train / {len(va_files)} val records; loading in background", flush=True)
    if guided:
        pairs = [(i, i + 1) for i in range(GUIDED_STEPS)]
        kw = [1] * GUIDED_STEPS
    elif mixed:
        pairs, kw = list(MIXED), list(MIXED.values())
    else:
        pairs = [(i, i + JUMP) for i in range(0, 28, JUMP)]
        kw = [0 if k < first_jump else (1 if first_jump else w) for k, w in enumerate(K_WEIGHTS)]
    n_jumps = len(pairs)

    def batch(rec, k):
        (a, b), st, sg = pairs[k], rec["states"], rec["sigmas"]
        if guided:
            x = rec["x"][a].cuda()
            hs = torch.cat([x, rec["img_lat"].cuda()], 1)
            return hs, rec["pe"].cuda(), rec["shapes"], sg[a].item(), rec["v"][a].cuda().float(), x.shape[1]
        x, x2 = st[a].cuda(), (rec["end8"] if mixed and b == 8 else st[b]).cuda()
        s, s2 = sg[a].item(), sg[b].item()
        target = (x2.float() - x.float()) / (s2 - s)
        hs = torch.cat([x, rec["img_lat"].cuda()], 1)
        return hs, rec["pe"].cuda(), rec["shapes"], s, target, x.shape[1]

    def loss_of(rec, k):
        hs, pe, shapes, s, target, n = batch(rec, k)
        ts = torch.tensor([s], device="cuda", dtype=torch.bfloat16)
        v = tr(hidden_states=hs, timestep=ts, encoder_hidden_states=pe, encoder_hidden_states_mask=None,
               img_shapes=shapes, return_dict=False)[0][:, :n]
        return torch.nn.functional.mse_loss(v.float(), target), target.pow(2).mean()

    val_set = [(f, k) for f in va_files[:12] for k in range(n_jumps)]

    @torch.no_grad()
    def val():
        tr.eval()
        tot, per_k = 0.0, [0.0] * n_jumps
        for f, k in val_set:
            l, ref_ = loss_of(data[f], k)
            r = (l / ref_).item()
            tot += r
            per_k[k] += r / (len(val_set) / n_jumps)
        tr.train()
        return tot / len(val_set), [round(x, 4) for x in per_k]

    out_dir = f"{DATA}/distill/ckpt/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    hist = {"val": [], "train": []}
    # resumable state: LoRA weights (fp32), optimizer, schedule, sampler RNG, history
    state_path, start = f"{out_dir}/state.pt", 0
    names = [n for n, _ in tr.named_parameters() if "lora_" in n]

    def save_state(step):
        t = time.time()
        torch.save({"step": step, "lora": {n: p.detach().cpu() for n, p in zip(names, params)},
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.getstate(), "hist": hist,
                    "rank": rank, "lr": lr}, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)
        VOLUMES[DATA].commit()
        print(f"state saved at step {step} ({time.time() - t:.0f} s)", flush=True)

    src = state_path if os.path.exists(state_path) else f"{DATA}/distill/ckpt/{init_from}/state.pt"
    if os.path.exists(state_path) or init_from:
        st = torch.load(src, map_location="cpu", weights_only=False)
        assert st["rank"] == rank and st["lr"] == lr, "state was written with other settings: use a new --tag"
        with torch.no_grad():
            for n, p in zip(names, params):
                p.copy_(st["lora"][n])
        if (mixed or guided) and src != state_path:               # new jump sizes: keep only the weights
            hist["val"].append((0, val()))
        else:
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            rng.setstate(st["rng"])
            hist, start = st["hist"], st["step"]
        del st
        print(f"{src}: start at step {start}; val rel-mse now {val()}, last recorded {hist['val'][-1]}", flush=True)
    else:
        v0 = val()
        hist["val"].append((0, v0))
        print("val rel-mse at step 0:", v0, flush=True)
    tr.train()
    run, t0 = 0.0, time.time()
    for step in range(start + 1, steps + 1):
        f = rng.choice(loaded_tr)
        k = rng.choices(range(n_jumps), weights=kw)[0]     # early (composition) jumps are the hard ones
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l, _ = loss_of(data[f], k)
        l.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        run += l.item()
        if step % 50 == 0:
            hist["train"].append((step, run / 50))
            print(f"step {step} loss {run / 50:.5f} {(time.time() - t0) / (step - start):.2f} s/it", flush=True)
            run = 0.0
        if step % val_every == 0 or step == steps:
            v = val()
            hist["val"].append((step, v))
            print("val rel-mse", step, v, flush=True)
        if step % save_every == 0 or step == steps:
            sd = get_peft_model_state_dict(tr)
            sd = {kk: vv.to(torch.bfloat16) for kk, vv in sd.items()}
            QwenImageEditPlusPipeline.save_lora_weights(f"{out_dir}/step{step}", transformer_lora_layers=sd)
            json.dump({"sigmas": [float(x) for x in data[tr_files[0]]["sigmas"][::JUMP]], "rank": rank,
                       "step": step, "hist": hist}, open(f"{out_dir}/step{step}/meta.json", "w"))
            VOLUMES[DATA].commit()
        if step % state_every == 0 or step == steps:
            save_state(step)
    return {"hist": hist, "seconds": time.time() - t_start, "s_per_it": (time.time() - t0) / max(1, steps - start)}


@app.local_entrypoint()
def main(steps: int = 6000, rank: int = 64, lr: float = 1e-4, tag: str = "s7r64", val_every: int = 500,
         save_every: int = 1000, state_every: int = 200, first_jump: int = 0, init_from: str = "",
         mixed: bool = False, guided: bool = False):
    import json
    r = train.remote(steps, rank, lr, tag, val_every, save_every, state_every, first_jump, init_from, mixed, guided)
    print(json.dumps({k: v for k, v in r.items() if k != "hist"}), r["hist"]["val"])
