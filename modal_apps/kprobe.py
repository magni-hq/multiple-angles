"""Kernel probe on the RTX PRO 6000: GEMM throughput at the model's shapes (BF16 / FP8 / NVFP4 via
torch._scaled_mm) and attention backends at the joint sequence length. No model load.

  modal run modal_apps/kprobe.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GPU, Timer, base, git_state, remote_env, with_repo, write_result  # noqa: E402

app = modal.App("angles-kprobe")
image = with_repo(base)

M = 8448            # ≈ joint tokens at 1024² edit (4096 target + 4096 ref + ~256 text)
D, F = 3072, 12288  # hidden, MLP
SHAPES = {"qkv/out (MxDxD)": (M, D, D), "mlp_up (MxFxD)": (M, F, D), "mlp_down (MxDxF)": (M, D, F)}


def _bench(fn, iters=20):
    import torch
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


@app.function(image=image, gpu=GPU, timeout=1800)
def run() -> dict:
    import torch
    import torch.nn.functional as Fn
    out = {"env": remote_env(), "gemm": {}, "attn": {}}
    dev = "cuda"
    for name, (m, n, k) in SHAPES.items():
        r = {}
        a = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
        w = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
        flop = 2 * m * n * k
        ms = _bench(lambda: a @ w.t())
        r["bf16"] = {"ms": round(ms, 3), "tflops": round(flop / ms / 1e9, 1)}
        a8, w8 = a.to(torch.float8_e4m3fn), w.to(torch.float8_e4m3fn)
        one = torch.ones((), device=dev)
        try:
            ms = _bench(lambda: torch._scaled_mm(a8, w8.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16))
            r["fp8_tensorwise"] = {"ms": round(ms, 3), "tflops": round(flop / ms / 1e9, 1)}
        except Exception as ex:  # noqa: BLE001
            r["fp8_tensorwise"] = repr(ex)[:300]
        try:
            sa = torch.ones(m, 1, device=dev)
            sb = torch.ones(1, n, device=dev)
            ms = _bench(lambda: torch._scaled_mm(a8, w8.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16))
            r["fp8_rowwise"] = {"ms": round(ms, 3), "tflops": round(flop / ms / 1e9, 1)}
            y0 = torch._scaled_mm(a8, w8.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
            y1 = torch._scaled_mm(a8, w8.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32, use_fast_accum=True)
            ms = _bench(lambda: torch._scaled_mm(a8, w8.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16,
                                                 use_fast_accum=True))
            r["fp8_rowwise_fastacc"] = {"ms": round(ms, 3), "tflops": round(flop / ms / 1e9, 1),
                                        "rel_diff_vs_fp32acc": ((y1 - y0).norm() / y0.norm()).item()}
        except Exception as ex:  # noqa: BLE001
            r["fp8_rowwise"] = repr(ex)[:300]
        # NVFP4: packed e2m1 (2 per byte) with e4m3 block scales per 16 elements, swizzled layout.
        try:
            a4 = torch.randint(0, 255, (m, k // 2), device=dev, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
            w4 = torch.randint(0, 255, (n, k // 2), device=dev, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)

            def sc(rows):
                rr = (rows + 127) // 128 * 128
                kk = (k // 16 + 3) // 4 * 4
                return torch.full((rr * kk,), 1.0, device=dev).to(torch.float8_e4m3fn)
            sa4, sb4 = sc(m), sc(n)
            ms = _bench(lambda: torch._scaled_mm(a4, w4.t(), scale_a=sa4, scale_b=sb4, out_dtype=torch.bfloat16))
            r["nvfp4"] = {"ms": round(ms, 3), "tflops": round(flop / ms / 1e9, 1)}
        except Exception as ex:  # noqa: BLE001
            r["nvfp4"] = repr(ex)[:300]
        out["gemm"][name] = r
        print(name, r)

    # Attention: B=1, 24 heads x 128, joint sequence M.
    q, k_, v = (torch.randn(1, 24, M, 128, device=dev, dtype=torch.bfloat16) for _ in range(3))
    aflop = 4 * 24 * M * M * 128
    mask = torch.ones(1, 1, 1, M, device=dev, dtype=torch.bool)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    for name, be, msk in (("flash", SDPBackend.FLASH_ATTENTION, None),
                          ("cudnn", SDPBackend.CUDNN_ATTENTION, None),
                          ("efficient_nomask", SDPBackend.EFFICIENT_ATTENTION, None),
                          ("efficient_mask (diffusers today)", SDPBackend.EFFICIENT_ATTENTION, mask)):
        try:
            with sdpa_kernel(be):
                ms = _bench(lambda: Fn.scaled_dot_product_attention(q, k_, v, attn_mask=msk), iters=10)
            out["attn"][name] = {"ms": round(ms, 3), "tflops": round(aflop / ms / 1e9, 1)}
        except Exception as ex:  # noqa: BLE001
            out["attn"][name] = repr(ex)[:300]
        print(name, out["attn"][name])
    # Per-forward estimate from the probe: 60 blocks x (4 MxDxD img-ish... ) is done offline from these numbers.
    return out


@app.local_entrypoint()
def main():
    with Timer() as t:
        r = run.remote()
    r["git"] = git_state()
    print(write_result("kprobe_RTXPRO6000", r))
