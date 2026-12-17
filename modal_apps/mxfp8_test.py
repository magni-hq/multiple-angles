"""MXFP8 kernel checks (copy of nvfp4_test with the MXFP8 kernels) on the RTX PRO 6000:
 1. Triton activation quant == PyTorch reference quant (bytes and swizzled scales), incl. ragged M.
 2. torch._scaled_mm(nvfp4) == dequantized matmul (validates nibble order + scale swizzle).
 3. NVFP4Linear timing / error at model shapes vs BF16 and FP8Linear (real block-30 weights).

  modal run modal_apps/nvfp4_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GPU, VOLUMES, Timer, base, git_state, hf_secret, remote_env, with_repo, write_result  # noqa: E402

app = modal.App("angles-mxfp8-test")
image = with_repo(base)


def _bench(fn, iters=30):
    import torch
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=1800)
def run() -> dict:
    import json
    import os

    import torch
    import torch.nn as nn
    sys.path.insert(0, "/root/repo")
    from engine.fast import FP8Linear
    from engine.kernels import mxfp8 as N
    out = {"env": remote_env(), "checks": {}, "layers": {}}
    g = torch.Generator(device="cuda").manual_seed(0)

    # 1. Triton quant vs reference
    for m, k in ((8448, 3072), (203, 3072), (130, 12288)):
        x = (torch.randn(m, k, device="cuda", generator=g) * 3).bfloat16()
        q1, s1, mp1 = N.quantize_act(x)
        q2, s2, mp2 = N.quantize_ref(x)
        bytes_eq = torch.equal(q1.view(torch.uint8), q2.view(torch.uint8))
        q1, q2 = q1.view(torch.uint8), q2.view(torch.uint8)
        sc_eq = torch.equal(s1.view(torch.uint8), s2.view(torch.uint8))
        nb = (q1.view(torch.uint8) != q2.view(torch.uint8)).sum().item()
        out["checks"][f"quant_{m}x{k}"] = {"bytes_equal": bytes_eq, "scales_equal": sc_eq, "mismatched_bytes": nb}
        print("quant", m, k, out["checks"][f"quant_{m}x{k}"], flush=True)

    # 2. scaled_mm vs dequantized reference
    m, n, k = 256, 512, 1024
    x = torch.randn(m, k, device="cuda", generator=g).bfloat16()
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.02).bfloat16()
    xq, xs, mp = N.quantize_act(x)
    wq, ws, np_ = N.quantize_ref(w)
    y = torch._scaled_mm(xq, wq[:n].t(), scale_a=xs, scale_b=ws, out_dtype=torch.float32)[:m]
    xd = N.dequantize_ref(xq, xs, mp, k)[:m]
    wd = N.dequantize_ref(wq, ws, np_, k)[:n]
    yref = xd @ wd.t()
    rel = ((y - yref).norm() / yref.norm()).item()
    out["checks"]["scaled_mm_vs_dequant_rel_err"] = rel
    out["checks"]["quant_vs_bf16_rel_err"] = ((yref - x.float() @ w.float().t()).norm() / (x.float() @ w.float().t()).norm()).item()
    print("scaled_mm vs dequant", rel, "quant err", out["checks"]["quant_vs_bf16_rel_err"], flush=True)

    # 3. layers
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    d = snapshot_download("Qwen/Qwen-Image-Edit-2511", allow_patterns=["transformer/*.json"])
    idx = json.load(open(os.path.join(d, "transformer/diffusion_pytorch_model.safetensors.index.json")))["weight_map"]
    M = 8448
    for short, pref in {"to_q": "transformer_blocks.30.attn.to_q", "mlp_up": "transformer_blocks.30.img_mlp.net.0.proj",
                        "mlp_down": "transformer_blocks.30.img_mlp.net.2"}.items():
        f = snapshot_download("Qwen/Qwen-Image-Edit-2511", allow_patterns=[f"transformer/{idx[pref + '.weight']}"])
        with safe_open(os.path.join(f, "transformer", idx[pref + ".weight"]), "pt", device="cuda") as fh:
            w, b = fh.get_tensor(pref + ".weight"), fh.get_tensor(pref + ".bias")
        n, k = w.shape
        lin = nn.Linear(k, n, device="cuda", dtype=torch.bfloat16)
        lin.weight.data.copy_(w)
        lin.bias.data.copy_(b)
        x = torch.randn(M, k, device="cuda", generator=g)
        x[:, torch.randperm(k, device="cuda", generator=g)[:8]] *= 30
        x = x.bfloat16()
        with torch.no_grad():
            ref = lin(x).float()
            r = {}
            for name, mod in (("bf16", lin), ("fp8", torch.compile(FP8Linear(lin))), ("mxfp8", N.MXFP8Linear(lin)), ("mxfp8_compiled", torch.compile(N.MXFP8Linear(lin)))):
                try:
                    yy = mod(x).float()
                    r[name] = {"ms": round(_bench(lambda: mod(x)), 3),
                               "rel_err": round(((yy - ref).norm() / ref.norm()).item(), 5)}
                except Exception as ex:  # noqa: BLE001
                    r[name] = repr(ex)[:400]
                print(short, name, r[name], flush=True)
            r["mx_quant_only_ms"] = round(_bench(lambda: N.quantize_act(x)), 3)
        out["layers"][short] = r
    return out


@app.local_entrypoint()
def main():
    with Timer() as t:
        r = run.remote()
    r["git"] = git_state()
    print(write_result("mxfp8test_RTXPRO6000", r))
