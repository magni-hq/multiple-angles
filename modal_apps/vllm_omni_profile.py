"""Kernel-level profile of vLLM-Omni's Qwen-Image-Edit-2511 denoising forward (exact BF16, fal preset).

  modal run modal_apps/vllm_omni_profile.py::main --variant fused   # per-forward timing + torch.profiler kernel table
  modal run modal_apps/vllm_omni_profile.py::ours_main         # same method for engine/fast.py exact mode
  modal run modal_apps/vllm_omni_profile.py::grep_main --pat "start_profile|torch.profiler"   # source search (CPU)
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comp_vllm_omni as comp  # noqa: E402
from common import GPU, VOLUMES, Timer, base, git_state, hf_secret, remote_env, with_repo, write_result  # noqa: E402,E501

app = modal.App("angles-vllm-omni-profile")
# Same vLLM-Omni 0.34.0 image as the competitor bench, plus comp_vllm_omni.py itself (model-dir helpers).
image = comp.image.add_local_file(Path(__file__).resolve().parent / "comp_vllm_omni.py", "/root/comp_vllm_omni.py")
# Our stack (same image as block_probe / baseline), for the same-method profile of engine/fast.py's exact mode.
ours_image = with_repo(base).add_local_file(Path(__file__).resolve().parent / "comp_vllm_omni.py",
                                            "/root/comp_vllm_omni.py")


def calib() -> dict:
    """Per-machine reference: the block's dominant GEMM shape and the joint attention via torch, plus clocks."""
    import subprocess

    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def t(fn, iters=20):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return round(s.elapsed_time(e) / iters, 4)
    x = torch.randn(8192, 3072, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn(12288, 3072, device="cuda", dtype=torch.bfloat16)
    w2 = torch.randn(3072, 12288, device="cuda", dtype=torch.bfloat16)
    h = torch.randn(8192, 12288, device="cuda", dtype=torch.bfloat16)
    wq = torch.randn(9216, 3072, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(1, 24, 8406, 128, device="cuda", dtype=torch.bfloat16)
    out = {"gemm_fc1_ms": t(lambda: F.linear(x, w1)), "gemm_fc2_ms": t(lambda: F.linear(h, w2)),
           "gemm_qkv_ms": t(lambda: F.linear(x, wq)), "torch": torch.__version__, "cuda": torch.version.cuda,
           "cublas_ver": torch._C._cuda_getCompiledVersion() if hasattr(torch._C, "_cuda_getCompiledVersion")
           else None}
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        out["sdpa_cudnn_ms"] = t(lambda: F.scaled_dot_product_attention(q, q, q))
    out["nvidia_smi"] = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,clocks.sm,clocks.max.sm,power.draw,temperature.gpu", "--format=csv,noheader"],
        capture_output=True, text=True).stdout.strip()
    del x, w1, w2, h, wq, q
    torch.cuda.empty_cache()
    return out


@app.function(image=image, timeout=600, cpu=2, memory=4096)
def grep(pat: str, pkg: str = "vllm_omni") -> str:
    import importlib
    import subprocess
    root = Path(importlib.import_module(pkg).__file__).parent
    return subprocess.run(["grep", "-rn", "--include=*.py", "-E", pat, str(root)], capture_output=True,
                          text=True).stdout[:20000]


@app.local_entrypoint()
def grep_main(pat: str, pkg: str = "vllm_omni"):
    print(grep.remote(pat, pkg))


def classify(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("sdpa", "fmha", "flash", "attention", "attn")) and "triton" not in n:
        return "attention"
    if any(k in n for k in ("gemm", "cutlass", "nvjet", "cublas", "gemv", "sm80_xmma", "sm90_xmma", "_mma", "wgmma",
                            "matmul", "splitk")):
        return "gemm"
    if n.startswith("triton_") or "triton" in n:
        return "triton_elementwise"
    if "memcpy" in n or "memset" in n:
        return "memcpy/memset"
    return "other_elementwise"


def kernel_table(trace_path: str, n_forwards: int) -> dict:
    """Chrome trace -> per-kernel-name totals (ms per denoising forward) and per-category totals."""
    import gzip
    import json
    from collections import defaultdict
    op = gzip.open if trace_path.endswith(".gz") else open
    with op(trace_path, "rt") as f:
        ev = json.load(f)
    ev = ev["traceEvents"] if isinstance(ev, dict) else ev
    tot, cnt = defaultdict(float), defaultdict(int)
    t0, t1 = None, None
    for e in ev:
        if e.get("ph") != "X" or e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        tot[e["name"]] += e.get("dur", 0.0)
        cnt[e["name"]] += 1
        ts = e["ts"]
        t0 = ts if t0 is None else min(t0, ts)
        t1 = ts + e.get("dur", 0) if t1 is None else max(t1, ts + e.get("dur", 0))
    rows = sorted(tot, key=lambda k: -tot[k])
    table = [{"name": k[:160], "cat": classify(k), "ms_per_fwd": round(tot[k] / 1e3 / n_forwards, 3),
              "calls_per_fwd": round(cnt[k] / n_forwards, 2), "us_per_call": round(tot[k] / cnt[k], 1)}
             for k in rows]
    cats = defaultdict(float)
    for r in table:
        cats[r["cat"]] += r["ms_per_fwd"]
    return {"n_forwards": n_forwards, "kernel_ms_per_fwd": round(sum(tot.values()) / 1e3 / n_forwards, 2),
            "span_ms_per_fwd": round((t1 - t0) / 1e3 / n_forwards, 2) if t0 is not None else None,
            "by_cat_ms_per_fwd": {k: round(v, 2) for k, v in sorted(cats.items(), key=lambda kv: -kv[1])},
            "top": table[:60]}


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def profile(variant: str = "fused", prof_steps: int = 2, time_steps: str = "2,8") -> dict:
    import glob
    import os
    import time

    sys.path.insert(0, "/root/repo")
    v = comp.VARIANTS[variant]
    assert v["lora"] == "fused", "profile the offline-fused transformer (exact BF16, no LoRA wrappers)"
    os.environ.update(v["env"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from PIL import Image

    from bench.inputs import SUBJECTS
    from engine import ref
    from engine.prompts import BENCH_POSES, pose_prompt
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_extras import build_image_to_image_prompt

    p = ref.PRESETS["fal"]
    tdir = f"{comp.FUSED_ROOT}/qie2511_angles/transformer"
    assert os.path.exists(f"{tdir}/config.json"), tdir
    model = comp.local_model_dir("fused", tdir, False)
    pdir = "/tmp/vprof"
    kw = dict(v["omni"])
    kw["profiler_config"] = {"profiler": "torch", "torch_profiler_dir": pdir, "torch_profiler_with_stack": False,
                             "torch_profiler_record_shapes": False, "torch_profiler_use_gzip": False}
    out = {"variant": variant, "omni_kwargs": {k: str(x) for k, x in kw.items()}, "env_vars": v["env"],
           "env": remote_env(), "calib": calib()}
    omni = Omni(model=model, **kw)
    subj = SUBJECTS[0][0]
    img = Image.open(f"{comp.DATA}/inputs/{subj}.png").convert("RGB")
    prompt = pose_prompt(*BENCH_POSES[0])

    def gen(steps: int) -> float:
        sp = OmniDiffusionSamplingParams(
            generator=torch.Generator(device="cuda").manual_seed(0), seed=0, true_cfg_scale=p.true_cfg,
            guidance_scale=1.0, num_inference_steps=steps, num_outputs_per_prompt=1)
        pd = build_image_to_image_prompt(model_class_name="QwenImageEditPlusPipeline", prompt=prompt,
                                         negative_prompt=" ", input_image=img)
        t = time.perf_counter()
        omni.generate(pd, sampling_params_list=[sp], use_tqdm=False)
        return time.perf_counter() - t

    out["warmup_s"] = [round(gen(p.steps), 2), round(gen(4), 2)]
    # Per-forward time without the profiler: difference of two step counts cancels encode/decode/overheads.
    s_lo, s_hi = (int(x) for x in time_steps.split(","))
    t_lo = min(gen(s_lo) for _ in range(2))
    t_hi = min(gen(s_hi) for _ in range(2))
    out["timing"] = {"steps": [s_lo, s_hi], "wall_s": [round(t_lo, 3), round(t_hi, 3)],
                     "ms_per_forward": round((t_hi - t_lo) / (2 * (s_hi - s_lo)) * 1e3, 2)}
    print("timing", out["timing"], flush=True)
    try:
        omni.start_profile()
        out["prof_wall_s"] = round(gen(prof_steps), 3)
        out["stop"] = str(omni.stop_profile())[:2000]
    except Exception as e:  # noqa: BLE001
        out["profile_err"] = repr(e)
    time.sleep(5)
    traces = sorted(glob.glob(f"{pdir}/**/*.json*", recursive=True), key=os.path.getmtime)
    out["traces"] = traces
    if traces:
        out["sizes_mb"] = [round(os.path.getsize(t) / 1e6, 1) for t in traces]
        out["kernels"] = kernel_table(traces[-1], 2 * prof_steps)
    try:
        omni.close()
    except Exception:  # noqa: BLE001
        pass
    return out


@app.local_entrypoint()
def main(variant: str = "fused", prof_steps: int = 2):
    import json
    with Timer() as t:
        r = profile.remote(variant, prof_steps)
    k = r.get("kernels", {})
    print(json.dumps({x: r.get(x) for x in ("timing", "prof_wall_s", "traces", "profile_err", "calib")}, indent=1))
    print("kernel ms/fwd", k.get("kernel_ms_per_fwd"), "span", k.get("span_ms_per_fwd"), k.get("by_cat_ms_per_fwd"))
    for row in k.get("top", [])[:45]:
        print(f'{row["ms_per_fwd"]:8.3f} ms {row["calls_per_fwd"]:7.1f}x {row["us_per_call"]:9.1f}us '
              f'{row["cat"]:18s} {row["name"][:110]}')
    print(write_result(f"vllmomni_profile_{variant}_RTXPRO6000", r))


@app.function(image=ours_image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def profile_ours(fast_cfg: str = "fp8=0,fused=1", prof_steps: int = 2, time_steps: str = "2,8") -> dict:
    """Same method for engine/fast.py: per-forward ms by step-count differencing, then a torch.profiler trace."""
    import dataclasses
    import time

    import torch
    sys.path.insert(0, "/root/repo")
    from PIL import Image

    from bench.inputs import SUBJECTS
    from engine import fast, ref
    from engine.prompts import BENCH_POSES, pose_prompt
    out = {"env": remote_env(), "calib": calib()}
    kw = {}
    for kv in filter(None, fast_cfg.split(",")):
        a, b = kv.split("=")
        typ = {f.name: f.type for f in dataclasses.fields(fast.FastCfg)}[a]
        kw[a] = (b not in ("0", "false", "")) if typ in (bool, "bool") else b
    cfg = fast.FastCfg(**kw)
    out["fast_cfg"] = dataclasses.asdict(cfg)
    p = ref.PRESETS["fal"]
    pipe = fast.load(p, cfg)
    img = Image.open(f"{comp.DATA}/inputs/{SUBJECTS[0][0]}.png").convert("RGB")
    prompt = pose_prompt(*BENCH_POSES[0])

    def gen(steps: int) -> float:
        torch.cuda.synchronize()
        t = time.perf_counter()
        ref.generate(pipe, dataclasses.replace(p, steps=steps), img, prompt, seed=0)
        torch.cuda.synchronize()
        return time.perf_counter() - t

    out["warmup_s"] = [round(gen(p.steps), 2), round(gen(4), 2)]
    s_lo, s_hi = (int(x) for x in time_steps.split(","))
    t_lo = min(gen(s_lo) for _ in range(2))
    t_hi = min(gen(s_hi) for _ in range(2))
    out["timing"] = {"steps": [s_lo, s_hi], "wall_s": [round(t_lo, 3), round(t_hi, 3)],
                     "ms_per_forward": round((t_hi - t_lo) / (2 * (s_hi - s_lo)) * 1e3, 2)}
    print("timing", out["timing"], flush=True)
    from torch.profiler import ProfilerActivity, profile as tprof
    with tprof(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        out["prof_wall_s"] = round(gen(prof_steps), 3)
    tr = "/tmp/ours_trace.json"
    prof.export_chrome_trace(tr)
    out["kernels"] = kernel_table(tr, 2 * prof_steps)
    return out


@app.local_entrypoint()
def ours_main(fast_cfg: str = "fp8=0,fused=1", prof_steps: int = 2):
    import json
    with Timer() as t:
        r = profile_ours.remote(fast_cfg, prof_steps)
    r["git"] = git_state()
    k = r.get("kernels", {})
    print(json.dumps({x: r.get(x) for x in ("timing", "prof_wall_s", "calib")}, indent=1))
    print("kernel ms/fwd", k.get("kernel_ms_per_fwd"), "span", k.get("span_ms_per_fwd"), k.get("by_cat_ms_per_fwd"))
    for row in k.get("top", [])[:45]:
        print(f'{row["ms_per_fwd"]:8.3f} ms {row["calls_per_fwd"]:7.1f}x {row["us_per_call"]:9.1f}us '
              f'{row["cat"]:18s} {row["name"][:110]}')
    print(write_result("ours_profile_exact_RTXPRO6000", r))


@app.function(image=ours_image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=1800)
def block_levers() -> dict:
    """One real block (engine/processor.py, compiled): the levers the vLLM-Omni comparison points at.
    bhsd=False keeps Q/K/V in [B, S, H, D] (cuDNN reads strided views) instead of a contiguous BHSD copy;
    gelu_epi=True runs img/txt fc1 as one cuBLASLt GEMM with the tanh-GELU epilogue (torch._addmm_activation)."""
    import copy

    import torch
    import torch.nn as nn
    sys.path.insert(0, "/root/repo")
    from diffusers import QwenImageTransformer2DModel

    from engine import processor
    out = {"env": remote_env(), "calib": calib()}
    tr = QwenImageTransformer2DModel.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="transformer",
                                                     torch_dtype=torch.bfloat16).to("cuda")
    blk = copy.deepcopy(tr.transformer_blocks[30])
    a = blk.attn
    a.img_qkv = processor.fuse_linears([a.to_q, a.to_k, a.to_v])
    a.txt_qkv = processor.fuse_linears([a.add_q_proj, a.add_k_proj, a.add_v_proj])
    a.set_processor(processor.FusedQwenAttnProcessor())
    g = torch.Generator(device="cuda").manual_seed(0)
    S_IMG, S_TXT = 8192, 214
    hs = torch.randn(1, S_IMG, 3072, device="cuda", generator=g).bfloat16()
    ehs = torch.randn(1, S_TXT, 3072, device="cuda", generator=g).bfloat16()
    temb = tr.time_text_embed(torch.tensor([0.5, 0.0], device="cuda").bfloat16(), hs)
    rope = tr.pos_embed([[(1, 64, 64), (1, 64, 64)]], max_txt_seq_len=S_TXT, device="cuda")
    mi = torch.tensor([[0] * 4096 + [1] * 4096], device="cuda", dtype=torch.int)
    del tr
    torch.cuda.empty_cache()

    class GeluFC1(nn.Module):
        def __init__(self, lin):
            super().__init__()
            self.weight, self.bias = lin.weight, lin.bias

        def forward(self, x):
            x2 = x.reshape(-1, x.shape[-1])
            y = torch._addmm_activation(self.bias, x2, self.weight.t(), use_gelu=True)
            return y.reshape(*x.shape[:-1], y.shape[-1])

    def call(b):
        return b(hidden_states=hs, encoder_hidden_states=ehs, encoder_hidden_states_mask=None, temb=temb,
                 image_rotary_emb=rope, modulate_index=mi)

    def bench(fn, iters=30):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return round(s.elapsed_time(e) / iters, 4)

    from torch.profiler import ProfilerActivity, profile as tprof
    with torch.no_grad():
        ref_e, ref_h = call(blk)
        variants = {"base_bhsd": (True, False), "bshd": (False, False), "base_gelu_epi": (True, True),
                    "bshd_gelu_epi": (False, True)}
        for name, (bhsd, gelu) in variants.items():
            b = copy.deepcopy(blk)
            if gelu:
                for m in (b.img_mlp, b.txt_mlp):
                    m.net[0] = GeluFC1(m.net[0].proj)
            processor.LAYOUT["bhsd"] = bhsd
            torch._dynamo.reset()
            cb = torch.compile(b)
            e1, h1 = call(cb)
            r = {"ms": bench(lambda: call(cb)),
                 "rel_img": ((h1.float() - ref_h.float()).norm() / ref_h.float().norm()).item(),
                 "rel_txt": ((e1.float() - ref_e.float()).norm() / ref_e.float().norm()).item()}
            with tprof(activities=[ProfilerActivity.CUDA]) as prof:
                call(cb)
                torch.cuda.synchronize()
            r["kernels"] = prof.key_averages().table(sort_by="cuda_time_total", row_limit=22, max_name_column_width=90)
            out[name] = r
            print(name, r["ms"], r["rel_img"], r["rel_txt"], flush=True)
            del cb, b
    processor.LAYOUT["bhsd"] = True
    return out


@app.local_entrypoint()
def levers_main():
    with Timer() as t:
        r = block_levers.remote()
    r["git"] = git_state()
    for k, v in r.items():
        if isinstance(v, dict) and "ms" in v:
            print(f"== {k}: {v['ms']} ms  rel_img {v['rel_img']:.2e} rel_txt {v['rel_txt']:.2e}\n{v['kernels']}")
    print(r["calib"])
    print(write_result("block_levers_RTXPRO6000", r))
