"""One transformer block, real weights, realistic shapes: stock diffusers processor vs engine/processor.py
(BF16, no quantization), output diff and timing, eager and compiled. Isolates processor-level bugs/regressions.

  modal run modal_apps/block_probe.py [--attn cudnn|sage2|sage3]
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GPU, VOLUMES, Timer, base, git_state, hf_secret, remote_env, with_repo, write_result  # noqa: E402

app = modal.App("angles-block-probe")
image = with_repo(base)


def _bench(fn, iters=10):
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


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=1800)
def run(attn: str = "cudnn", quant: str = "", mode_test: bool = False) -> dict:
    import copy

    import torch
    sys.path.insert(0, "/root/repo")
    from diffusers import QwenImageTransformer2DModel

    from engine import processor
    out = {"env": remote_env()}
    tr = QwenImageTransformer2DModel.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="transformer",
                                                     torch_dtype=torch.bfloat16).to("cuda")
    tr.set_attention_backend("_native_cudnn")
    blk = tr.transformer_blocks[30]
    g = torch.Generator(device="cuda").manual_seed(0)
    S_IMG, S_TXT = 8192, 214
    img_shapes = [[(1, 64, 64), (1, 64, 64)]]
    hs = torch.randn(1, S_IMG, 3072, device="cuda", generator=g).bfloat16()
    ehs = torch.randn(1, S_TXT, 3072, device="cuda", generator=g).bfloat16()
    t = torch.tensor([0.5, 0.0], device="cuda").bfloat16()
    temb = tr.time_text_embed(t, hs)
    rope = tr.pos_embed(img_shapes, max_txt_seq_len=S_TXT, device="cuda")
    modulate_index = torch.tensor([[0] * 4096 + [1] * 4096], device="cuda", dtype=torch.int)

    def call(b):
        return b(hidden_states=hs, encoder_hidden_states=ehs, encoder_hidden_states_mask=None, temb=temb,
                 image_rotary_emb=rope, modulate_index=modulate_index)

    fused = copy.deepcopy(blk)
    a = fused.attn
    a.img_qkv = processor.fuse_linears([a.to_q, a.to_k, a.to_v])
    a.txt_qkv = processor.fuse_linears([a.add_q_proj, a.add_k_proj, a.add_v_proj])
    a.set_processor(processor.FusedQwenAttnProcessor())
    processor.ATTN_IMPL["name"] = attn
    if quant in ("fp8", "fp4mlp", "fp4all"):
        from engine.fast import FUSED_LINEARS, MLP_LINEARS, FP8Linear, _swap
        from engine.kernels.nvfp4 import NVFP4Linear
        for pth in FUSED_LINEARS:
            use4 = quant == "fp4all" or (quant == "fp4mlp" and pth in MLP_LINEARS)
            _swap(fused, pth, NVFP4Linear if use4 else FP8Linear)
    with torch.no_grad():
        e0, h0 = call(blk)
        e1, h1 = call(fused)
        out["diff_img_rel"] = ((h1.float() - h0.float()).norm() / h0.float().norm()).item()
        out["diff_txt_rel"] = ((e1.float() - e0.float()).norm() / e0.float().norm()).item()
        out["stock_eager_ms"] = _bench(lambda: call(blk))
        out["fused_eager_ms"] = _bench(lambda: call(fused))
        cb, cf = torch.compile(blk), torch.compile(fused)
        out["stock_compiled_ms"] = _bench(lambda: call(cb))
        out["fused_compiled_ms"] = _bench(lambda: call(cf))
        processor.ROPE["real"] = False
        e2, h2 = call(fused)
        processor.ROPE["real"] = True
        e3, h3 = call(fused)
        out["rope_real_vs_complex_rel"] = ((h3.float() - h2.float()).norm() / h2.float().norm()).item()
        torch._dynamo.reset()
        processor.ROPE["real"] = False
        cf2 = torch.compile(fused)
        out["fused_compiled_complex_rope_ms"] = _bench(lambda: call(cf2))
        processor.ROPE["real"] = True
        torch._dynamo.reset()
        cf = torch.compile(fused)
        out["fused_compiled_real_rope_ms"] = _bench(lambda: call(cf))
        # fused joint QKV kernel and GELU epilogue (A/B on the same block, BF16 unless quant=fp8)
        from engine import fast as F_
        e_a, h_a = call(fused)
        processor.QKV_KERNEL["on"] = True
        e_b, h_b = call(fused)
        out["qkvkernel_vs_unfused_img_rel"] = ((h_b.float() - h_a.float()).norm() / h_a.float().norm()).item()
        out["qkvkernel_vs_stock_img_rel"] = ((h_b.float() - h0.float()).norm() / h0.float().norm()).item()
        out["unfused_vs_stock_img_rel"] = ((h_a.float() - h0.float()).norm() / h0.float().norm()).item()
        res = {}
        for qk in (False, True):
            for ge in (False, True):
                fb = copy.deepcopy(fused)
                if ge:
                    for mlp in (fb.img_mlp, fb.txt_mlp):
                        mlp.net[0] = F_.GeluProj(mlp.net[0])
                processor.QKV_KERNEL["on"] = qk
                torch._dynamo.reset()
                cfx = torch.compile(fb)
                cfx(hidden_states=hs, encoder_hidden_states=ehs, encoder_hidden_states_mask=None, temb=temb,
                    image_rotary_emb=rope, modulate_index=modulate_index)
                res[f"qkv{int(qk)}_gelu{int(ge)}"] = _bench(lambda: cfx(
                    hidden_states=hs, encoder_hidden_states=ehs, encoder_hidden_states_mask=None, temb=temb,
                    image_rotary_emb=rope, modulate_index=modulate_index), 20)
                del fb
        out["ab_compiled_ms"] = res
        # inductor max-autotune (Triton GEMM templates vs cuBLAS) on the qkv-kernel + gelu variant
        if mode_test:
            fb = copy.deepcopy(fused)
            for mlp in (fb.img_mlp, fb.txt_mlp):
                mlp.net[0] = F_.GeluProj(mlp.net[0])
            processor.QKV_KERNEL["on"] = True
            torch._dynamo.reset()
            cma = torch.compile(fb, mode="max-autotune-no-cudagraphs")
            kw = dict(hidden_states=hs, encoder_hidden_states=ehs, encoder_hidden_states_mask=None, temb=temb,
                      image_rotary_emb=rope, modulate_index=modulate_index)
            cma(**kw)
            out["maxautotune_qkv1_gelu1_ms"] = _bench(lambda: cma(**kw), 20)
        processor.QKV_KERNEL["on"] = False
        # CFG batching: one batch-2 call vs two batch-1 calls (same text length here)
        hs2, ehs2 = torch.cat([hs, hs]), torch.cat([ehs, ehs])
        t2 = torch.tensor([0.5, 0.5, 0.0, 0.0], device="cuda").bfloat16()
        temb2 = tr.time_text_embed(t2, hs2)
        mi2 = torch.cat([modulate_index, modulate_index])
        cfb = torch.compile(fused)

        def call2():
            return cfb(hidden_states=hs2, encoder_hidden_states=ehs2, encoder_hidden_states_mask=None, temb=temb2,
                       image_rotary_emb=rope, modulate_index=mi2)
        out["batch2_compiled_ms"] = _bench(call2, 20)
        out["batch1x2_compiled_ms"] = 2 * _bench(lambda: call(cfb), 20)
        for lay in ():
            processor.LAYOUT["bhsd"] = lay
            torch._dynamo.reset()
            cfl = torch.compile(fused)
            out[f"fused_compiled_bhsd{int(lay)}_ms_{len([k for k in out if 'bhsd' in k])}"] = _bench(lambda: call(cfl), 20)
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            call(cf)
            torch.cuda.synchronize()
        out["fused_compiled_top_kernels"] = prof.key_averages().table(sort_by="cuda_time_total", row_limit=30)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            call(cb)
            torch.cuda.synchronize()
        out["stock_compiled_top_kernels"] = prof.key_averages().table(sort_by="cuda_time_total", row_limit=12)
    for k, v in out.items():
        print(k, v if not isinstance(v, str) or len(v) < 200 else "\n" + v, flush=True)
    return out


@app.local_entrypoint()
def main(attn: str = "cudnn", quant: str = "", mode_test: bool = False):
    with Timer() as t:
        r = run.remote(attn, quant, mode_test)
    r["git"] = git_state()
    print(write_result(f"blockprobe_{attn}{quant}_RTXPRO6000", r))
