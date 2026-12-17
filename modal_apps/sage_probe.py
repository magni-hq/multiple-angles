"""SageAttention 2 (INT8 QK / FP8 PV) and SageAttention 3 (FP4, Blackwell sm_120) vs cuDNN SDPA at the joint
sequence length; accuracy vs FP32-accumulated SDPA on realistic-scale Q/K/V. Builds from source in a CUDA devel image.

  modal run modal_apps/sage_probe.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GPU, Timer, git_state, remote_env, write_result  # noqa: E402

app = modal.App("angles-sage-probe")

devel = (
    modal.Image.from_registry("nvidia/cuda:13.0.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "build-essential", "ninja-build", "libgl1", "libglib2.0-0")
    .pip_install("torch", "numpy", "packaging", "wheel", "setuptools", "ninja", "triton")
    .env({"TORCH_CUDA_ARCH_LIST": "12.0", "CC": "gcc", "CXX": "g++", "MAX_JOBS": "16", "EXT_PARALLEL": "4", "NVCC_APPEND_FLAGS": "--threads 4"})
    .run_commands(
        "git clone --depth 1 https://github.com/thu-ml/SageAttention /opt/sage",
        "cd /opt/sage && sed -i s/c++17/c++20/g setup.py && pip install --no-build-isolation . 2>&1 | tail -40",
        gpu=GPU,
    )
    .run_commands(
        "cd /opt/sage/sageattention3_blackwell && pip install --no-build-isolation . 2>&1 | tail -5 || echo SAGE3_BUILD_FAILED",
        gpu=GPU,
    )
    .add_local_file(Path(__file__).resolve().parent / "common.py", "/root/common.py")
)

S = 8448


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


@app.function(image=devel, gpu=GPU, timeout=1800)
def run() -> dict:
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    out = {"env": remote_env(), "attn": {}}
    g = torch.Generator(device="cuda").manual_seed(0)
    # RMS-normed q/k (QK-norm in the model) plus a RoPE-like per-channel skew; v ~ N(0,1).
    q = torch.randn(1, 24, S, 128, device="cuda", generator=g)
    k = torch.randn(1, 24, S, 128, device="cuda", generator=g)
    skew = torch.linspace(0.3, 3.0, 128, device="cuda")
    q, k = (q * skew).bfloat16(), (k * skew + 0.5).bfloat16()  # k mean offset: what Sage's K-smoothing targets
    v = torch.randn(1, 24, S, 128, device="cuda", generator=g).bfloat16()
    with sdpa_kernel(SDPBackend.MATH):
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
    flop = 4 * 24 * S * S * 128

    def rec(name, fn):
        try:
            o = fn().float()
            if o.shape != ref.shape:
                o = o.transpose(1, 2) if o.transpose(1, 2).shape == ref.shape else o
            err = ((o - ref).norm() / ref.norm()).item()
            cos = F.cosine_similarity(o.flatten(), ref.flatten(), dim=0).item()
            ms = _bench(fn)
            out["attn"][name] = {"ms": round(ms, 3), "tflops": round(flop / ms / 1e9, 1), "rel_err": round(err, 5),
                                 "cos": round(cos, 6)}
        except Exception as ex:  # noqa: BLE001
            out["attn"][name] = repr(ex)[:500]
        print(name, out["attn"][name], flush=True)

    def cudnn():
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v)
    rec("cudnn_bf16", cudnn)
    try:
        import sageattention as sa
        out["sage_version"] = getattr(sa, "__version__", "src")
        rec("sage2_auto", lambda: sa.sageattn(q, k, v, tensor_layout="HND", is_causal=False))
        for fn_name in ("sageattn_qk_int8_pv_fp8_cuda", "sageattn_qk_int8_pv_fp16_cuda", "sageattn_qk_int8_pv_fp16_triton"):
            f = getattr(sa, fn_name, None)
            if f is not None:
                kw = {"pv_accum_dtype": "fp32+fp32"} if fn_name == "sageattn_qk_int8_pv_fp8_cuda" else {}
                rec(fn_name, lambda f=f, kw=kw: f(q, k, v, tensor_layout="HND", is_causal=False, **kw))
    except Exception as ex:  # noqa: BLE001
        out["sage2_import"] = repr(ex)[:500]
    try:
        from sageattn3 import sageattn3_blackwell  # type: ignore
        rec("sage3_fp4", lambda: sageattn3_blackwell(q, k, v, is_causal=False))
    except Exception as ex:  # noqa: BLE001
        out["sage3_import"] = repr(ex)[:500]
    print(out, flush=True)
    return out


@app.local_entrypoint()
def main():
    with Timer() as t:
        r = run.remote()
    r["git"] = git_state()
    print(write_result("sageprobe_RTXPRO6000", r))
