"""Deterministic numerics probe (no chaotic end-to-end divergence): capture real transformer inputs from BF16
fal-preset runs (2 subjects x 1 pose, steps 0/7/14/21/27, cond + uncond), then replay them under per-layer
precision variants and report the relative error of the transformer output (noise prediction) vs BF16.

  modal run modal_apps/numerics_probe.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU, VOLUMES, Timer, git_state, hf_secret, remote_env, sage, with_repo, write_result  # noqa: E402

app = modal.App("angles-numerics-probe")
image = with_repo(sage)

STEPS = (0, 7, 14, 21, 27)


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def run(variants: str = "") -> dict:
    import torch
    import torch.nn as nn
    from PIL import Image
    sys.path.insert(0, "/root/repo")
    from engine import processor, ref
    from engine.fast import FP8Linear
    from engine.kernels.nvfp4 import NVFP4Linear
    from engine.prompts import pose_prompt

    p = ref.PRESETS["fal"]
    pipe = ref.load(p)
    tr = pipe.transformer
    processor.install(tr)                      # fused QKV, cuDNN attention (BF16 baseline = this path)
    processor.ATTN_IMPL["name"] = "cudnn"

    # ---- capture inputs
    caps, calls = [], {"n": 0}
    orig = tr.forward

    def cap_fwd(*a, **k):
        i = calls["n"]
        calls["n"] += 1
        if (i // 2) in STEPS:
            caps.append({kk: (v.detach().clone() if torch.is_tensor(v) else v) for kk, v in k.items()})
        return orig(*a, **k)
    tr.forward = cap_fwd
    names = ("attn.img_qkv", "attn.txt_qkv", "attn.to_out.0", "attn.to_add_out", "img_mlp.net.0.proj",
             "img_mlp.net.2", "txt_mlp.net.0.proj", "txt_mlp.net.2")
    amax_ch, hooks = {}, []
    for bi, blk in enumerate(tr.transformer_blocks):
        for n in names:
            def hk(_m, a, key=(bi, n)):
                x = a[0].detach().reshape(-1, a[0].shape[-1]).abs().amax(0).float()
                amax_ch[key] = torch.maximum(amax_ch[key], x) if key in amax_ch else x
            hooks.append(blk.get_submodule(n).register_forward_pre_hook(hk))
    for s in ("sneaker", "person"):
        calls["n"] = 0
        img = Image.open(f"{DATA}/inputs/{s}.png").convert("RGB")
        ref.generate(pipe, p, img, pose_prompt(90, 30, 1.0), seed=3)
    tr.forward = orig
    for h in hooks:
        h.remove()
    pipe.text_encoder.to("cpu")       # free 16 GB: replay needs BF16 + two FP8 copies of the transformer
    pipe.vae.to("cpu")
    torch.cuda.empty_cache()
    for c in caps:
        if c.get("encoder_hidden_states_mask") is not None and bool(c["encoder_hidden_states_mask"].all()):
            c["encoder_hidden_states_mask"] = None

    @torch.no_grad()
    def outputs():
        return [tr(**c)[0].float() for c in caps]
    base = outputs()

    # ---- switchable linears
    class Switch(nn.Module):
        def __init__(self, lin, ach, alpha=0.5):
            super().__init__()
            self.lin = lin
            self.f8 = FP8Linear(lin)
            self.f4 = None
            self.mode = "bf16"
            wch = lin.weight.detach().abs().amax(0).float().clamp(min=1e-5)          # per input channel
            sm = (ach.clamp(min=1e-5) ** alpha / wch ** (1 - alpha)).clamp(min=1e-2, max=1e2)
            ls = nn.Linear(lin.in_features, lin.out_features, bias=lin.bias is not None, device="cuda",
                           dtype=torch.bfloat16)
            with torch.no_grad():
                ls.weight.copy_((lin.weight.float() * sm[None, :]).bfloat16())
                if lin.bias is not None:
                    ls.bias.copy_(lin.bias)
            self.f8s = FP8Linear(ls)
            self.register_buffer("inv_sm", (1.0 / sm).bfloat16())
            self._wq_mode = ""
            del ls

        def fq(self, t, dim_groups=None, axis=-1):
            """Fake-quantize to FP8 E4M3 with a scale per row (axis -1 reduced) or per group of 128 along -1."""
            tf = t.float()
            if dim_groups:
                sh = tf.shape
                g = tf.reshape(*sh[:-1], sh[-1] // dim_groups, dim_groups)
                s = (g.abs().amax(-1, keepdim=True) / 448.0).clamp(min=1e-12)
                return ((g / s).to(torch.float8_e4m3fn).float() * s).reshape(sh).to(t.dtype)
            s = (tf.abs().amax(axis, keepdim=True) / 448.0).clamp(min=1e-12)
            return ((tf / s).to(torch.float8_e4m3fn).float() * s).to(t.dtype)

        def forward(self, x):
            m = self.mode
            if m in ("w8", "a8", "a8g", "w8g_a8g", "w8_a8g", "w8g_a8"):
                w = self.lin.weight
                if m in ("w8", "w8_a8g"):
                    w = self._wq if hasattr(self, "_wq") and self._wq_mode == "row" else self._set_wq("row")
                if m in ("w8g_a8g", "w8g_a8"):
                    w = self._wq if hasattr(self, "_wq") and self._wq_mode == "g" else self._set_wq("g")
                xx = x
                if m in ("a8", "w8g_a8"):
                    xx = self.fq(x)
                if m in ("a8g", "w8g_a8g", "w8_a8g"):
                    xx = self.fq(x, 128)
                return torch.nn.functional.linear(xx, w, self.lin.bias)
            if self.mode == "fp8":
                return self.f8(x)
            if self.mode == "fp8s":
                return self.f8s(x * self.inv_sm)
            if self.mode == "fp4":
                if self.f4 is None:
                    self.f4 = NVFP4Linear(self.lin)
                return self.f4(x)
            return self.lin(x)

    def _set_wq(self, how):
        w = self.lin.weight
        self._wq = self.fq(w) if how == "row" else self.fq(w, 128)   # row: per output channel
        self._wq_mode = how
        return self._wq
    Switch._set_wq = _set_wq

    sw = {}
    for bi, blk in enumerate(tr.transformer_blocks):
        for n in names:
            parent_path, _, leaf = n.rpartition(".")
            parent = blk.get_submodule(parent_path)
            old = parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf)
            s_ = Switch(old, amax_ch[(bi, n)])
            if leaf.isdigit():
                parent[int(leaf)] = s_
            else:
                setattr(parent, leaf, s_)
            sw[(bi, n)] = s_
    torch.cuda.empty_cache()

    def set_modes(fn):
        for (bi, n), s_ in sw.items():
            s_.mode = fn(bi, n)

    nb = len(tr.transformer_blocks)
    V = {
        "bf16_rerun": (lambda b, n: "bf16", "cudnn"),
        "bf16_sage2": (lambda b, n: "bf16", "sage2"),
        "fp8_all": (lambda b, n: "fp8", "cudnn"),
        "fp8_all_sage2": (lambda b, n: "fp8", "sage2"),
        "fp8_no_mlp_down": (lambda b, n: "bf16" if n.endswith("net.2") else "fp8", "cudnn"),
        "fp8_no_attn_out": (lambda b, n: "bf16" if n in ("attn.to_out.0", "attn.to_add_out") else "fp8", "cudnn"),
        "fp8_no_txt": (lambda b, n: "bf16" if n.startswith("txt") or n in ("attn.txt_qkv", "attn.to_add_out") else "fp8", "cudnn"),
        "fp8_bf16_first2_last2": (lambda b, n: "bf16" if b < 2 or b >= nb - 2 else "fp8", "cudnn"),
        "fp8_bf16_first4_last4": (lambda b, n: "bf16" if b < 4 or b >= nb - 4 else "fp8", "cudnn"),
        "fp8_bf16_first2": (lambda b, n: "bf16" if b < 2 else "fp8", "cudnn"),
        "fp8_bf16_last2": (lambda b, n: "bf16" if b >= nb - 2 else "fp8", "cudnn"),
        "fp8_bf16_last1": (lambda b, n: "bf16" if b >= nb - 1 else "fp8", "cudnn"),
        "fp8s_all": (lambda b, n: "fp8s", "cudnn"),
        "fp8s_bf16_first2_last2": (lambda b, n: "bf16" if b < 2 or b >= nb - 2 else "fp8s", "cudnn"),
        "fp8s_bf16_ends_sage2": (lambda b, n: "bf16" if b < 2 or b >= nb - 2 else "fp8s", "sage2"),
        # fake-quant (emulated) granularity study
        "fq_w8_row": (lambda b, n: "w8", "cudnn"),
        "fq_a8_row": (lambda b, n: "a8", "cudnn"),
        "fq_a8_g128": (lambda b, n: "a8g", "cudnn"),
        "fq_w8row_a8g128": (lambda b, n: "w8_a8g", "cudnn"),
        "fq_w8g128_a8row": (lambda b, n: "w8g_a8", "cudnn"),
        "fq_w8g128_a8g128": (lambda b, n: "w8g_a8g", "cudnn"),
        "fq_w8g_a8g_bf16_first2": (lambda b, n: "bf16" if b < 2 else "w8g_a8g", "cudnn"),
    }
    if variants:
        V = {k: v for k, v in V.items() if k in variants.split(",")}
    out = {"env": remote_env(), "n_inputs": len(caps), "steps": STEPS, "variants": {}}
    for name, (fn, attn) in V.items():
        set_modes(fn)
        processor.ATTN_IMPL["name"] = attn
        res = outputs()
        errs = [((r - b).norm() / b.norm()).item() for r, b in zip(res, base)]
        per_step = {}
        for i, e in enumerate(errs):
            per_step.setdefault(STEPS[(i // 2) % len(STEPS)], []).append(e)
        out["variants"][name] = {"mean_rel_err": round(sum(errs) / len(errs), 5), "max_rel_err": round(max(errs), 5),
                                 "per_step_mean": {k: round(sum(v) / len(v), 5) for k, v in per_step.items()}}
        print(name, out["variants"][name], flush=True)
    return out


@app.local_entrypoint()
def main(variants: str = ""):
    with Timer() as t:
        r = run.remote(variants)
    r["git"] = git_state()
    print(write_result("numerics_RTXPRO6000", r))
