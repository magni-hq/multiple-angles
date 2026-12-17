"""Linear-layer probe at the model's shapes, *including* activation quantization: our FP8Linear (eager and
compiled), torchao NVFP4 (dynamic activation), FlashInfer fp4_quantize + mm_fp4. Real block-30 weights
(angles LoRA not fused; irrelevant for timing / relative error), Gaussian activations with a few outlier channels.

  modal run modal_apps/fp4_probe.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GPU, VOLUMES, Timer, base, git_state, hf_secret, remote_env, with_repo, write_result  # noqa: E402

app = modal.App("angles-fp4-probe")
image = with_repo(base.pip_install("torchao", "flashinfer-python"))

M = 8448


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
    import copy
    import json
    import os

    import torch
    import torch.nn as nn
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    sys.path.insert(0, "/root/repo")
    from engine.fast import FP8Linear

    out = {"env": remote_env(), "layers": {}}
    for mod in ("torchao", "flashinfer"):
        try:
            out[f"{mod}_version"] = __import__(mod).__version__
        except Exception as ex:  # noqa: BLE001
            out[f"{mod}_version"] = repr(ex)
    d = snapshot_download("Qwen/Qwen-Image-Edit-2511", allow_patterns=["transformer/*.json"])
    idx = json.load(open(os.path.join(d, "transformer/diffusion_pytorch_model.safetensors.index.json")))["weight_map"]
    names = {"to_q": "transformer_blocks.30.attn.to_q", "mlp_up": "transformer_blocks.30.img_mlp.net.0.proj",
             "mlp_down": "transformer_blocks.30.img_mlp.net.2"}
    g = torch.Generator(device="cuda").manual_seed(0)
    for short, pref in names.items():
        f = snapshot_download("Qwen/Qwen-Image-Edit-2511", allow_patterns=[f"transformer/{idx[pref + '.weight']}"])
        with safe_open(os.path.join(f, "transformer", idx[pref + ".weight"]), "pt", device="cuda") as fh:
            w, b = fh.get_tensor(pref + ".weight"), fh.get_tensor(pref + ".bias")
        n, k = w.shape
        lin = nn.Linear(k, n, bias=True, device="cuda", dtype=torch.bfloat16)
        lin.weight.data.copy_(w)
        lin.bias.data.copy_(b)
        x = torch.randn(M, k, device="cuda", generator=g, dtype=torch.float32)
        x[:, torch.randperm(k, device="cuda", generator=g)[:8]] *= 30  # outlier channels, as in DiT activations
        x = x.to(torch.bfloat16)
        with torch.no_grad():
            ref = lin(x).float()
        r = {}

        def rec(name, m):
            try:
                with torch.no_grad():
                    y = m(x).float()
                    err = ((y - ref).norm() / ref.norm()).item()
                    ms = _bench(lambda: m(x))
                r[name] = {"ms": round(ms, 3), "rel_err": round(err, 5), "tflops": round(2 * M * n * k / ms / 1e9, 1)}
            except Exception as ex:  # noqa: BLE001
                r[name] = repr(ex)[:400]
            print(short, name, r[name], flush=True)

        rec("bf16", lin)
        f8 = FP8Linear(lin)
        rec("fp8_eager", f8)
        rec("fp8_compiled", torch.compile(f8))
        try:
            from torchao.prototype.mx_formats import NVFP4InferenceConfig  # type: ignore
            from torchao.quantization import quantize_
            m4 = copy.deepcopy(lin)
            quantize_(m4, NVFP4InferenceConfig())
            rec("torchao_nvfp4", m4)
            rec("torchao_nvfp4_compiled", torch.compile(m4))
        except Exception as ex:  # noqa: BLE001
            r["torchao_nvfp4"] = repr(ex)[:400]
            print(short, "torchao", r["torchao_nvfp4"], flush=True)
        try:
            import flashinfer
            wg = w.float().abs().max()
            w_gs = (448 * 6 / wg).float()
            w4, w4s = flashinfer.fp4_quantize(w, w_gs)

            def fi(xx):
                xg = (448 * 6 / xx.float().abs().max()).float()
                x4, x4s = flashinfer.fp4_quantize(xx, xg)
                alpha = 1.0 / (xg * w_gs)
                return flashinfer.mm_fp4(x4, w4.T, x4s, w4s.T, alpha, torch.bfloat16) + b
            rec("flashinfer_nvfp4", fi)
        except Exception as ex:  # noqa: BLE001
            r["flashinfer_nvfp4"] = repr(ex)[:400]
            print(short, "flashinfer", r["flashinfer_nvfp4"], flush=True)
        out["layers"][short] = r
    return out


@app.local_entrypoint()
def main():
    with Timer() as t:
        r = run.remote()
    r["git"] = git_state()
    print(write_result("fp4probe_RTXPRO6000", r))
