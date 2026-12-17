"""Competitors from the open-source diffusers ecosystem, measured per docs/BENCH_PROTOCOL.md on one RTX PRO 6000.

Systems (output dir /data/out/<system>_<preset>_<tag>):
  * diffcompile      : stock diffusers BF16, LoRA fused, regional torch.compile (compile_repeated_blocks,
                       max-autotune-no-cudagraphs) + best mask-capable attention backend + diffusers' inductor
                       flags. Exact math (no caching, no quantization).
  * diffcompile_fp8  : same + torchao float8 dynamic-activation / float8 weight (per-row) on the transformer.
  * cachedit         : diffcompile + cache-dit DBCache (+TaylorSeer). Changes the math -> quality gate.
  * nunchaku         : Nunchaku SVDQuant W4A4 (NVFP4 on sm_120) community 2511 checkpoint + angles LoRA.

  modal run modal_apps/comp_diffusers_eco.py::probe
  modal run modal_apps/comp_diffusers_eco.py::main --system diffcompile --preset fal --tag smoke
  modal run modal_apps/comp_diffusers_eco.py::main --system cachedit --preset fal --tag std
  then: modal run modal_apps/baseline.py::gate --ref fal_std --cand cachedit_fal_std
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, GPU, VOLUMES, Timer, base, git_state, hf_secret, remote_env, with_repo, write_result  # noqa: E402

app = modal.App("angles-comp-diffusers-eco")

eco_image = with_repo(base.pip_install("cache-dit", "torchao"))

# Nunchaku wheels target specific torch builds; newest wheel is torch 2.12 / CUDA 13.0 (torch 2.15 is not built).
NUNCHAKU_WHL = ("https://github.com/nunchaku-ai/nunchaku/releases/download/v1.3.0dev20260306/"
                "nunchaku-1.3.0.dev20260306+cu13.0torch2.12-cp312-cp312-linux_x86_64.whl")
nk_image = with_repo(
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.12.*", "torchvision", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install(NUNCHAKU_WHL)
    .pip_install("diffusers @ git+https://github.com/huggingface/diffusers", "transformers", "accelerate", "peft",
                 "safetensors", "sentencepiece", "huggingface_hub[hf_transfer]", "pillow", "numpy")
    .env({"HF_HOME": "/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONUNBUFFERED": "1"})
)

ATTN_CANDIDATES = ["native", "_native_cudnn", "_native_efficient", "_native_flash", "flash", "sage"]


# ----------------------------------------------------------------------------------------------- shared runner
def _run_set(pipe, preset, odir: str, n_inputs: int, n_poses: int, gen=None) -> dict:
    """Warm up on subject 0 with every pose prompt (>= 2 calls; covers each text length so compiled systems do
    not recompile inside the timed loop), then time each image end to end."""
    import os
    import time

    import torch
    from PIL import Image

    from bench.inputs import SUBJECTS
    from engine import ref
    from engine.prompts import BENCH_POSES, pose_prompt
    gen = gen or (lambda img, prompt, seed: ref.generate(pipe, preset, img, prompt, seed))
    os.makedirs(odir, exist_ok=True)
    subj = [s for s, _ in SUBJECTS[:n_inputs]]
    imgs = {s: Image.open(f"{DATA}/inputs/{s}.png").convert("RGB") for s in subj}
    warm = []
    for k in list(range(n_poses)) + [0]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen(imgs[subj[0]], pose_prompt(*BENCH_POSES[k]), k)
        torch.cuda.synchronize()
        warm.append(round(time.perf_counter() - t0, 3))
        print(f"warmup {k}: {warm[-1]:.2f}s", flush=True)
    runs = []
    for s in subj:
        for k, pose in enumerate(BENCH_POSES[:n_poses]):
            prompt = pose_prompt(*pose)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            img = gen(imgs[s], prompt, k)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            img.save(f"{odir}/{s}_{k:02d}.png")
            runs.append({"subject": s, "pose": pose, "prompt": prompt, "seed": k, "wall_s": round(wall, 3),
                         "size": list(img.size)})
            print(f"{s} {prompt}: {wall:.2f}s", flush=True)
    VOLUMES[DATA].commit()
    walls = sorted(r["wall_s"] for r in runs)
    return {"warmup_calls_s": warm, "warmup_s": round(sum(warm), 1), "runs": runs,
            "median_wall_s": walls[len(walls) // 2],
            "p90_wall_s": walls[min(len(walls) - 1, int(round(0.9 * (len(walls) - 1))))],
            "mean_wall_s": round(sum(walls) / len(walls), 3), "out_dir": odir,
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


# ----------------------------------------------------------------------------------------------------- probe
@app.function(image=eco_image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=1800)
def probe_eco() -> dict:
    """Versions, attention-backend support/speed at the real shape (with the text mask diffusers passes)."""
    import importlib.metadata as md
    import time

    import torch
    out = {"env": remote_env()}
    for p in ("cache-dit", "torchao", "diffusers", "torch"):
        try:
            out[p] = md.version(p)
        except Exception as e:  # noqa: BLE001
            out[p] = repr(e)
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    # Qwen-Image-Edit 1024x1024 edit: 4096 target + 4096 reference image tokens + ~200 text tokens; 24 heads x 128.
    L, T = 8192, 200
    q, k, v = (torch.randn(1, L + T, 24, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    mask = torch.ones(1, 1, 1, L + T, dtype=torch.bool, device="cuda")
    ref_o = None
    res = {}
    for be in ATTN_CANDIDATES:
        for m in (mask, None):
            key = f"{be}{'_mask' if m is not None else '_nomask'}"
            try:
                o = dispatch_attention_fn(q, k, v, attn_mask=m, backend=be)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(10):
                    dispatch_attention_fn(q, k, v, attn_mask=m, backend=be)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 100
                if ref_o is None:
                    ref_o = o.float()
                res[key] = {"ms": round(ms, 3), "max_err_vs_native": round((o.float() - ref_o).abs().max().item(), 4)}
            except Exception as e:  # noqa: BLE001
                res[key] = {"error": repr(e)[:300]}
    out["attn"] = res
    try:
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow, quantize_
        lin = torch.nn.Sequential(torch.nn.Linear(3072, 12288)).cuda().bfloat16()
        x = torch.randn(4096, 3072, device="cuda", dtype=torch.bfloat16)
        y0 = lin(x)
        quantize_(lin, Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()))
        y1 = lin(x)
        out["torchao_fp8"] = {"ok": True, "rel_err": ((y1 - y0).norm() / y0.norm()).item(), "w": type(lin[0].weight).__name__}
    except Exception as e:  # noqa: BLE001
        out["torchao_fp8"] = {"error": repr(e)[:500]}
    try:
        import subprocess
        out["cache_dit_generate_list"] = subprocess.run([sys.executable, "-m", "cache_dit.generate", "list"],
                                                        capture_output=True, text=True, timeout=120).stdout[-3000:]
        import cache_dit
        out["cache_dit_api"] = [n for n in dir(cache_dit) if not n.startswith("_")]
    except Exception as e:  # noqa: BLE001
        out["cache_dit_error"] = repr(e)[:500]
    return out


# ---------------------------------------------------------------------------------------- diffusers ecosystem
def _load_eco(preset, system: str, attn: str, mode: str, cache_cfg: str):
    import torch

    from engine import ref
    info = {}
    pipe = ref.load(preset)                      # BF16, LoRA(s) fused + unloaded, preset scheduler
    tr = pipe.transformer
    if system == "diffcompile_fp8":
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow, quantize_
        quantize_(tr, Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()))
        info["quant"] = "torchao Float8DynamicActivationFloat8WeightConfig(PerRow) on all transformer Linears"
    if system == "diffcompile_fp8img":
        # The stock all-Linear FP8 recipe gives NaN (black images): the text-stream linears (add_*_proj,
        # to_add_out, txt_mlp, txt_mod) overflow. Quantize only the image-stream linears of the blocks.
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow, quantize_

        def keep(m, fqn):
            return (isinstance(m, torch.nn.Linear) and fqn.startswith("transformer_blocks.")
                    and ".txt_" not in fqn and "add_" not in fqn and "to_add_out" not in fqn)
        quantize_(tr, Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()), filter_fn=keep)
        info["quant"] = ("torchao Float8DynamicActivationFloat8WeightConfig(PerRow) on image-stream block Linears "
                         "(to_qkv/to_out, img_mlp, img_mod); text stream BF16")
    if attn:
        tr.set_attention_backend(attn)
        info["attn_backend"] = attn
    try:
        pipe.vae.to(memory_format=torch.channels_last_3d)   # Qwen VAE is a 3D (video) conv VAE
        info["vae_memory_format"] = "channels_last_3d"
    except Exception as e:  # noqa: BLE001
        info["vae_memory_format_error"] = repr(e)[:200]
    if system == "cachedit":
        import cache_dit
        from cache_dit import DBCacheConfig, TaylorSeerCalibratorConfig
        kv = dict(x.split("=") for x in cache_cfg.split(",") if x) if cache_cfg else {}
        if preset.lightning:   # cache-dit CLI preset for qwen_image_edit_2511_lightning, 4 steps
            d = dict(Fn=16, Bn=16, rdt=0.8, warmup=2, mc=1, mcc=1, ts=0, sep=0)
        else:                  # cache-dit CLI defaults for `--cache-config DBCache --calibrator-config taylorseer`
            d = dict(Fn=1, Bn=0, rdt=0.12, warmup=8, mc=-1, mcc=3, ts=1, sep=1)
        d.update(kv)
        cc = dict(Fn_compute_blocks=int(d["Fn"]), Bn_compute_blocks=int(d["Bn"]),
                  residual_diff_threshold=float(d["rdt"]), max_warmup_steps=int(d["warmup"]),
                  max_cached_steps=int(d["mc"]), max_continuous_cached_steps=int(d["mcc"]),
                  enable_separate_cfg=bool(int(d["sep"])))   # true CFG runs cond/uncond as separate calls
        order = int(d["ts"])
        cache_dit.enable_cache(pipe, cache_config=DBCacheConfig(**cc),
                               calibrator_config=TaylorSeerCalibratorConfig(taylorseer_order=order) if order else None)
        info["cache_dit"] = {**cc, "taylorseer_order": order}
    if mode:
        import torch._dynamo
        import torch._inductor.config as ic
        torch._dynamo.config.cache_size_limit = 64
        # Inductor flags from the diffusers "speed up inference" guide.
        ic.conv_1x1_as_mm = True
        ic.coordinate_descent_tuning = True
        ic.coordinate_descent_check_all_directions = True
        ic.epilogue_fusion = False
        fg = True
        if system == "cachedit":   # cache-dit's own compile path: its inductor configs, regional, fullgraph off
            import cache_dit
            cache_dit.set_compile_configs()
            torch.set_float32_matmul_precision("high")
            fg = False
        tr.compile_repeated_blocks(fullgraph=fg, mode=mode)
        info["compile"] = {"how": f"transformer.compile_repeated_blocks(fullgraph={fg})", "mode": mode}
    return pipe, info


@app.function(image=eco_image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def bench_eco(system: str, preset_name: str, tag: str, n_inputs: int, n_poses: int, attn: str, mode: str,
              cache_cfg: str = "") -> dict:
    sys.path.insert(0, "/root/repo")
    import importlib.metadata as md
    import time

    from engine import ref
    p = ref.PRESETS[preset_name]
    t0 = time.perf_counter()
    pipe, info = _load_eco(p, system, attn, mode, cache_cfg)
    out = {"env": remote_env(), "system": system, "preset": preset_name, "config": info,
           "load_s": round(time.perf_counter() - t0, 1)}
    for pk in ("cache-dit", "torchao"):
        try:
            out["env"][pk] = md.version(pk)
        except Exception:  # noqa: BLE001
            pass
    out.update(_run_set(pipe, p, f"{DATA}/out/{system}_{preset_name}_{tag}", n_inputs, n_poses))
    if system == "cachedit":
        try:
            import cache_dit
            out["cache_stats"] = repr(cache_dit.summary(pipe))[:3000]
        except Exception as e:  # noqa: BLE001
            out["cache_stats_error"] = repr(e)[:300]
    return out


# --------------------------------------------------------------------------------------------------- nunchaku
# There is no official Nunchaku 2511 checkpoint and Nunchaku's Qwen transformer (v1.3.0dev, main) has neither
# 2511's `zero_cond_t` (reference-image tokens modulated with t=0) nor Qwen LoRA support. We therefore:
#   * run Nunchaku blocks under diffusers' own QwenImageTransformer2DModel.forward (which builds modulate_index
#     and the doubled temb) and give Nunchaku's block a zero_cond_t-aware forward (same math as diffusers'), and
#   * apply LoRAs the way Nunchaku's FLUX LoRA path does: concatenate LoRA A/B onto each SVDQ W4A4 layer's
#     low-rank branch (proj_down/proj_up, unpacked -> concat -> repacked), so the fused kernel computes it.
NK_REPO = "QuantFunc/Nunchaku-Qwen-Image-EDIT-2511"
NK_DEFAULT = "nunchaku_qwen_image_edit_2511_balance_fp4.safetensors"   # rank 128 (QuantFunc "balanced")


def _nk_modulate(x, mod_params, index=None):
    shift, scale, gate = mod_params.chunk(3, dim=-1)   # Nunchaku folded the "+1" of scale into the weights
    if index is not None:
        b = shift.size(0) // 2
        idx = index.unsqueeze(-1)
        shift = torch_where(idx, shift[:b], shift[b:])
        scale = torch_where(idx, scale[:b], scale[b:])
        gate = torch_where(idx, gate[:b], gate[b:])
        return x * scale + shift, gate
    return x * scale.unsqueeze(1) + shift.unsqueeze(1), gate.unsqueeze(1)


def torch_where(idx, a, b):
    import torch
    return torch.where(idx == 0, a.unsqueeze(1), b.unsqueeze(1))


def _nk_block_forward(self, hidden_states, encoder_hidden_states, encoder_hidden_states_mask, temb,
                      image_rotary_emb=None, joint_attention_kwargs=None, modulate_index=None):
    def reorder(p):  # Nunchaku stores mod params interleaved [B, dim*6] -> [B, 6*dim]
        return p.view(p.shape[0], -1, 6).transpose(1, 2).reshape(p.shape[0], -1)
    zc = getattr(self, "zero_cond_t", False)
    img_mod_params = reorder(self.img_mod(temb))
    if zc:
        temb = temb.chunk(2, dim=0)[0]
    else:
        modulate_index = None
    txt_mod_params = reorder(self.txt_mod(temb))
    img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)
    txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)
    img_modulated, img_gate1 = _nk_modulate(self.img_norm1(hidden_states), img_mod1, modulate_index)
    txt_modulated, txt_gate1 = _nk_modulate(self.txt_norm1(encoder_hidden_states), txt_mod1)
    img_attn, txt_attn = self.attn(hidden_states=img_modulated, encoder_hidden_states=txt_modulated,
                                   encoder_hidden_states_mask=encoder_hidden_states_mask,
                                   image_rotary_emb=image_rotary_emb, **(joint_attention_kwargs or {}))
    hidden_states = hidden_states + img_gate1 * img_attn
    encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_attn
    img_modulated2, img_gate2 = _nk_modulate(self.img_norm2(hidden_states), img_mod2, modulate_index)
    hidden_states = hidden_states + img_gate2 * self.img_mlp(img_modulated2)
    txt_modulated2, txt_gate2 = _nk_modulate(self.txt_norm2(encoder_hidden_states), txt_mod2)
    encoder_hidden_states = encoder_hidden_states + txt_gate2 * self.txt_mlp(txt_modulated2)
    return encoder_hidden_states, hidden_states


def _lora_sd(repo: str, weight_name: str, revision: str | None = None) -> dict:
    """LoRA as {module_path: (A [r,in], B [out,r]) with alpha folded into B}, diffusers module naming."""
    import torch
    from diffusers import QwenImageEditPlusPipeline
    kw = {"weight_name": weight_name}
    if revision:
        kw["revision"] = revision
    sd = QwenImageEditPlusPipeline.lora_state_dict(repo, **kw)
    alphas = {}
    if isinstance(sd, tuple):
        sd, alphas = sd[0], (sd[1] or {})
    out = {}
    for k, a in sd.items():
        if ".lora_A." not in k:
            continue
        mod = k.split(".lora_A.")[0].removeprefix("transformer.")
        b = sd[k.replace(".lora_A.", ".lora_B.")]
        alpha = alphas.get(k.split(".lora_A.")[0] + ".alpha") if alphas else None
        s = (float(alpha) / a.shape[0]) if alpha is not None else 1.0
        out[mod] = (a.to(torch.bfloat16), (b.float() * s).to(torch.bfloat16))
    return out


FUSED = {"attn.to_q": ("attn.to_qkv", 0), "attn.to_k": ("attn.to_qkv", 1), "attn.to_v": ("attn.to_qkv", 2),
         "attn.add_q_proj": ("attn.add_qkv_proj", 0), "attn.add_k_proj": ("attn.add_qkv_proj", 1),
         "attn.add_v_proj": ("attn.add_qkv_proj", 2)}


class _PyLoRA:
    """Fallback for non-SVDQ targets (e.g. AWQ W4A16 modulation linears): y += (x A^T) B^T outside the kernel."""

    def __init__(self, mod, a, b):
        self.a, self.b = a, b
        self.h = mod.register_forward_hook(lambda m, i, o: o + (i[0] @ self.a.t()) @ self.b.t())


def _nk_apply_loras(tr, loras: list[dict], scales: list[float], interleave_mod: bool = True) -> dict:
    """Concatenate LoRAs into each SVDQ layer's low-rank branch. Returns stats + an undo closure."""
    import torch
    from nunchaku.lora.flux.nunchaku_converter import pack_lowrank_weight, unpack_lowrank_weight
    from nunchaku.models.linear import SVDQW4A4Linear
    per_layer: dict[str, list] = {}           # nunchaku module path -> [(A, B, out_slice_idx or None)]
    for sd, sc in zip(loras, scales):
        for mod, (a, b) in sd.items():
            if not mod.startswith("transformer_blocks."):
                per_layer.setdefault(mod, []).append((a, b * sc, None))
                continue
            _, i, local = mod.split(".", 2)
            tgt, part = FUSED.get(local, (local, None))
            per_layer.setdefault(f"transformer_blocks.{i}.{tgt}", []).append((a, b * sc, part))
    undo, stats = [], {"svdq_layers": 0, "py_layers": 0, "unmatched": [], "ranks_added": set()}
    for path, items in per_layer.items():
        try:
            m = tr.get_submodule(path)
        except AttributeError:
            stats["unmatched"].append(path)
            continue
        dev = next(m.parameters()).device
        if isinstance(m, SVDQW4A4Linear):
            down = unpack_lowrank_weight(m.proj_down.data, down=True)     # [r, in]
            up = unpack_lowrank_weight(m.proj_up.data, down=False)        # [out, r]
            r0 = m.rank
            downs, ups = [down[:r0]], [up[:, :r0]]
            n_out = m.out_features
            for a, b, part in items:
                bb = torch.zeros(n_out, a.shape[0], dtype=up.dtype, device=dev)
                if part is None:
                    bb[:] = b.to(dev)
                else:
                    w = n_out // 3
                    bb[part * w:(part + 1) * w] = b.to(dev)
                downs.append(a.to(dev, up.dtype))
                ups.append(bb)
                stats["ranks_added"].add(a.shape[0])
            nd, nu = torch.cat(downs, 0), torch.cat(ups, 1)
            r = nd.shape[0]
            pad = (-r) % 16
            if pad:
                nd = torch.cat([nd, nd.new_zeros(pad, nd.shape[1])], 0)
                nu = torch.cat([nu, nu.new_zeros(nu.shape[0], pad)], 1)
            old = (m.proj_down, m.proj_up, m.rank)
            m.proj_down = torch.nn.Parameter(pack_lowrank_weight(nd, down=True), requires_grad=False)
            m.proj_up = torch.nn.Parameter(pack_lowrank_weight(nu, down=False), requires_grad=False)
            m.rank = r + pad

            def _u(m=m, old=old):
                m.proj_down, m.proj_up, m.rank = old
            undo.append(_u)
            stats["svdq_layers"] += 1
        else:
            for a, b, part in items:
                assert part is None, path
                if path.endswith(("img_mod.1", "txt_mod.1")) and not interleave_mod:
                    pass
                elif path.endswith(("img_mod.1", "txt_mod.1")):
                    # Nunchaku's AWQ modulation linear emits [dim, 6] interleaved rows (see reorder() in the
                    # block forward), diffusers' LoRA B is [6, dim]: permute B's rows to match.
                    b = b.reshape(6, -1, b.shape[1]).transpose(0, 1).reshape(-1, b.shape[1])
                p = _PyLoRA(m, a.to(dev), b.to(dev))
                undo.append(p.h.remove)
            stats["py_layers"] += 1
            stats.setdefault("py_types", set()).add(type(m).__name__)
    stats["undo"] = lambda: [u() for u in undo]
    return stats


def _nk_lightning_scheduler():
    import math

    from diffusers import FlowMatchEulerDiscreteScheduler
    return FlowMatchEulerDiscreteScheduler.from_config({   # identical to engine/ref.py
        "base_image_seq_len": 256, "base_shift": math.log(3), "invert_sigmas": False,
        "max_image_seq_len": 8192, "max_shift": math.log(3), "num_train_timesteps": 1000,
        "shift": 1.0, "shift_terminal": None, "stochastic_sampling": False, "time_shift_type": "exponential",
        "use_beta_sigmas": False, "use_dynamic_shifting": True, "use_exponential_sigmas": False,
        "use_karras_sigmas": False})


def _nk_load(preset, nk_file: str, zero_cond: bool = True, with_lora: bool = True):
    import json

    import torch
    from diffusers import QwenImageEditPlusPipeline
    from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel
    from huggingface_hub import hf_hub_download
    from nunchaku import NunchakuQwenImageTransformer2DModel
    from nunchaku.models.transformers.transformer_qwenimage import NunchakuQwenImageTransformerBlock
    from nunchaku.utils import get_precision
    from safetensors import safe_open

    from engine import ref
    path = hf_hub_download(NK_REPO, nk_file)
    VOLUMES["/hf"].commit()
    with safe_open(path, "pt") as f:
        meta = f.metadata() or {}
    info = {"checkpoint": f"{NK_REPO}/{nk_file}", "precision": get_precision(),
            "quantization_config": json.loads(meta.get("quantization_config", "{}")),
            "ckpt_config": json.loads(meta.get("config", "{}"))}
    NunchakuQwenImageTransformer2DModel.forward = QwenImageTransformer2DModel.forward
    NunchakuQwenImageTransformerBlock.forward = _nk_block_forward
    tr = NunchakuQwenImageTransformer2DModel.from_pretrained(path, torch_dtype=torch.bfloat16, device="cuda")
    tr.zero_cond_t = zero_cond
    for b in tr.transformer_blocks:
        b.zero_cond_t = zero_cond
    info["zero_cond_t"] = zero_cond
    pipe = QwenImageEditPlusPipeline.from_pretrained(ref.BASE_ID, transformer=tr, torch_dtype=torch.bfloat16)
    if preset.lightning:
        pipe.scheduler = _nk_lightning_scheduler()
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    loras, scales = [], []
    if with_lora:
        loras.append(_lora_sd(ref.LORA_ID, ref.LORA_FILE, ref.LORA_REV))
        scales.append(preset.lora_scale)
        if preset.lightning:
            loras.append(_lora_sd(ref.LIGHTNING_ID, "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"))
            scales.append(1.0)
        st = _nk_apply_loras(tr, loras, scales)
        info["lora"] = {k: (sorted(v) if isinstance(v, set) else v) for k, v in st.items() if k != "undo"}
        info["lora"]["n_modules_per_lora"] = [len(x) for x in loras]
        info["lora"]["sample_keys"] = [sorted(x)[:4] for x in loras]
        pipe._nk_undo = st["undo"]
    return pipe, info


@app.function(image=nk_image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def check_nk(nk_file: str = NK_DEFAULT) -> dict:
    """Transformer-level agreement with the BF16 diffusers reference (angles LoRA fused) on real inputs:
    nunchaku {zero_cond_t on/off} x {LoRA on/off}. Cosine of the predicted velocity, cond pass, step 10 of 28."""
    sys.path.insert(0, "/root/repo")
    import importlib.metadata as md

    import torch
    from PIL import Image

    from engine import ref
    from engine.prompts import BENCH_POSES, pose_prompt
    out = {"env": remote_env()}
    for pk in ("nunchaku", "torch", "diffusers"):
        out[pk] = md.version(pk)
    p = ref.PRESETS["fal"]
    bf = ref.load(p)
    cap = {}

    def pre(_m, args, kwargs):
        cap["n"] = cap.get("n", 0) + 1
        if cap["n"] == 21:                           # step 10, cond pass (cond/uncond alternate)
            cap["kw"] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()}
    h = bf.transformer.register_forward_pre_hook(pre, with_kwargs=True)
    img = Image.open(f"{DATA}/inputs/sneaker.png").convert("RGB")
    ref.generate(bf, p, img, pose_prompt(*BENCH_POSES[2]), 2)
    h.remove()
    kw = cap["kw"]
    with torch.no_grad():
        y_ref = bf.transformer(**kw)[0].float()
    bf.transformer.to("cpu")
    del bf
    torch.cuda.empty_cache()
    pipe, info = _nk_load(p, nk_file, zero_cond=True, with_lora=True)
    out["load_info"] = info
    tr = pipe.transformer

    def cos(y):
        return round(torch.nn.functional.cosine_similarity(y.flatten(), y_ref.flatten(), dim=0).item(), 5)
    res = {}
    with torch.no_grad():
        for zc in (True, False):
            tr.zero_cond_t = zc
            for b in tr.transformer_blocks:
                b.zero_cond_t = zc
            res[f"zc{int(zc)}_lora1"] = cos(tr(**kw)[0].float())
        tr.zero_cond_t = True
        for b in tr.transformer_blocks:
            b.zero_cond_t = True
        pipe._nk_undo()
        res["zc1_lora0"] = cos(tr(**kw)[0].float())
        loras = [_lora_sd(ref.LORA_ID, ref.LORA_FILE, ref.LORA_REV)]
        st = _nk_apply_loras(tr, loras, [1.0], interleave_mod=False)
        res["zc1_lora1_mod_not_interleaved"] = cos(tr(**kw)[0].float())
        st["undo"]()
    out["cos_vs_bf16_lora"] = res
    return out


@app.function(image=nk_image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def bench_nk(system: str, preset_name: str, tag: str, n_inputs: int, n_poses: int, nk_file: str = "") -> dict:
    sys.path.insert(0, "/root/repo")
    import importlib.metadata as md
    import time

    from engine import ref
    p = ref.PRESETS[preset_name]
    t0 = time.perf_counter()
    pipe, info = _nk_load(p, nk_file or NK_DEFAULT)
    out = {"env": remote_env(), "system": system, "preset": preset_name, "config": info,
           "load_s": round(time.perf_counter() - t0, 1)}
    out["env"]["nunchaku"] = md.version("nunchaku")
    out.update(_run_set(pipe, p, f"{DATA}/out/{system}_{preset_name}_{tag}", n_inputs, n_poses))
    return out


@app.function(image=nk_image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def prof_nk(nk_file: str = NK_DEFAULT) -> str:
    """Top CUDA kernels of one Nunchaku transformer forward at the benchmark shape (explains its speed)."""
    sys.path.insert(0, "/root/repo")
    import torch
    from PIL import Image

    from engine import ref
    from engine.prompts import BENCH_POSES, pose_prompt
    p = ref.PRESETS["fal"]
    pipe, _ = _nk_load(p, nk_file)
    img = Image.open(f"{DATA}/inputs/sneaker.png").convert("RGB")
    cap = {}

    def pre(_m, args, kwargs):
        cap.setdefault("kw", {k: (v.clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()})
    h = pipe.transformer.register_forward_pre_hook(pre, with_kwargs=True)
    ref.generate(pipe, p, img, pose_prompt(*BENCH_POSES[2]), 2)
    h.remove()
    tr, kw = pipe.transformer, cap["kw"]
    with torch.no_grad():
        for _ in range(2):
            tr(**kw)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as pr:
            tr(**kw)
            torch.cuda.synchronize()
    return pr.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=90)


@app.function(image=eco_image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def debug_fp8() -> dict:
    """torchao FP8 produced NaN/black images: find which layers. Transformer-level cos vs BF16, eager."""
    sys.path.insert(0, "/root/repo")
    import copy

    import torch
    from PIL import Image
    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow, quantize_

    from engine import ref
    from engine.prompts import BENCH_POSES, pose_prompt
    p = ref.PRESETS["fal"]
    pipe = ref.load(p)
    cap = {}

    def pre(_m, args, kwargs):
        cap["n"] = cap.get("n", 0) + 1
        if cap["n"] == 21:
            cap["kw"] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()}
    h = pipe.transformer.register_forward_pre_hook(pre, with_kwargs=True)
    ref.generate(pipe, p, Image.open(f"{DATA}/inputs/sneaker.png").convert("RGB"), pose_prompt(*BENCH_POSES[2]), 2)
    h.remove()
    kw = cap["kw"]
    import gc
    pipe.to("cpu")
    tr0 = pipe.transformer
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    with torch.no_grad():
        y0 = copy.deepcopy(tr0).cuda()(**kw)[0].float()
    torch.cuda.empty_cache()
    stats = {}
    for name, fn in {
        "all_linears": None,
        "blocks_only": lambda m, fqn: isinstance(m, torch.nn.Linear) and fqn.startswith("transformer_blocks."),
        "blocks_no_txt": lambda m, fqn: (isinstance(m, torch.nn.Linear) and fqn.startswith("transformer_blocks.")
                                         and ".txt_" not in fqn and "add_" not in fqn and "to_add_out" not in fqn),
        "blocks_no_mod": lambda m, fqn: (isinstance(m, torch.nn.Linear) and fqn.startswith("transformer_blocks.")
                                         and "_mod." not in fqn),
    }.items():
        tr = copy.deepcopy(tr0).cuda()
        quantize_(tr, Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()), filter_fn=fn)
        with torch.no_grad():
            y = tr(**kw)[0].float()
        stats[name] = {"nan": bool(torch.isnan(y).any()), "inf": bool(torch.isinf(y).any()),
                       "cos": torch.nn.functional.cosine_similarity(torch.nan_to_num(y).flatten(), y0.flatten(), dim=0).item()}
        print(name, stats[name], flush=True)
        del tr, y
        gc.collect()
        torch.cuda.empty_cache()
    return stats


# ------------------------------------------------------------------------------------------------ entrypoints
@app.local_entrypoint()
def fp8debug():
    with Timer() as t:
        print(debug_fp8.remote())


@app.local_entrypoint()
def nkprof(nk_file: str = NK_DEFAULT):
    with Timer() as t:
        print(prof_nk.remote(nk_file))


@app.local_entrypoint()
def nkcheck(nk_file: str = NK_DEFAULT):
    import json
    with Timer() as t:
        r = check_nk.remote(nk_file)
    print(json.dumps(r, indent=1, default=str))
    print(write_result("nunchaku_check_RTXPRO6000", {**r, "git": git_state()}))


@app.local_entrypoint()
def probe():
    import json
    with Timer() as t:
        r = probe_eco.remote()
    print(json.dumps(r, indent=1, default=str))


@app.local_entrypoint()
def main(system: str = "diffcompile", preset: str = "fal", tag: str = "smoke", attn: str = "_native_cudnn",
         mode: str = "max-autotune-no-cudagraphs", cache_cfg: str = "", nk_file: str = ""):
    n_inputs, n_poses = (6, 12) if tag.startswith("x72") else (6, 4) if tag.startswith("std") else (2, 3)
    with Timer() as t:
        if system.startswith("nunchaku"):
            r = bench_nk.remote(system, preset, tag, n_inputs, n_poses, nk_file)
        else:
            r = bench_eco.remote(system, preset, tag, n_inputs, n_poses, attn, mode, cache_cfg)
    r["git"] = git_state()
    r["wall_clock_container_s"] = round(t.s, 1)
    path = write_result(f"{system}_{preset}_RTXPRO6000_{tag}", r)
    print(f"{system} {preset} {tag}: median {r['median_wall_s']} s  p90 {r['p90_wall_s']} s  warmup {r['warmup_s']} s"
          f"  -> {path}")
