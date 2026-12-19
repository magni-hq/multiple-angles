"""Fast path v1 on top of the diffusers pipeline (same scheduler, steps, CFG and RNG as engine/ref.py).

Levers (each switchable, so every one is A/B'd against the reference):
  * nomask : drop the all-true text mask so SDPA can use a flash-class kernel (diffusers always passes a mask,
             which pins attention to the memory-efficient kernel: 8.4 ms vs 2.6 ms per block at 8.4k tokens).
  * attn   : attention backend for diffusers' dispatcher ("_native_cudnn", "_native_flash", "native").
  * fp8    : transformer-block linears as FP8 e4m3, per-output-channel weight scales, per-token dynamic
             activation scales, torch._scaled_mm rowwise (LoRA fused into BF16 weights before quantizing).
  * compile: torch.compile of each transformer block (fuses the activation quant into its producers).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch
import torch._dynamo
import torch.nn as nn

from engine import ref

FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max


@dataclass(frozen=True)
class FastCfg:
    nomask: bool = True
    attn: str = "_native_cudnn"
    fp8: bool = True
    compile: bool = True
    fp4: str = ""          # "", "mlp" (MLP linears NVFP4, rest FP8) or "all" (every block linear NVFP4)
    vae_compile: bool = False  # torch.compile the VAE encoder/decoder
    te_compile: bool = False   # torch.compile the Qwen2.5-VL language model (dynamic shapes)
    te_static: bool = False    # compile it with static shapes instead (needs pre-warm of every encoded length)
    bf16_blocks: str = ""  # dot-separated block indices kept in BF16 (e.g. "0.1.58.59"); the error-sensitive ends
    cache: str = ""        # "" | "dbc" (DBCache F1B0 rdt .12 warmup 8 max-consecutive 3 + TaylorSeer o1, per-CFG-branch)
                           # | "dbc_v" (F1B0 rdt .24 warmup 4 max-consecutive 3, no TaylorSeer: vLLM-Omni example)
                           # | "dbc_l" (cache-dit's lightning preset F16B16 rdt .8 warmup 2 max 1)
    cache_rdt: str = ""    # override residual_diff_threshold
    cache_warmup: str = "" # override max_warmup_steps
    fp8_from_step: str = ""  # int K: BF16 for denoising steps < K (composition/pose forms), FP8 from step K on
    late_attn: str = ""      # attention kernel for the FP8 steps only (e.g. "sage2"); needs fused=1
    qkv_kernel: bool = False # engine/kernels/joint_qkv.py fused norm+RoPE+cat (needs fused=1)
    gelu_epi: bool = False   # BF16 MLP up-proj with cuBLASLt GELU epilogue (torch._addmm_activation)
    vae2d: bool = False      # single-frame VAE: causal Conv3d -> exact Conv2d on the last temporal kernel slice
    early8: str = ""         # with fp8_from_step: linear groups kept FP8 in the BF16 steps (mlp_up.mlp_down.qkv.out)
    early8_blocks: str = ""  # "lo-hi" block range for early8 (default all 60)
    ckv: str = ""            # int K: engine/ckv.py, reuse step K-1's condition-image K/V from step K on (no cache)
    ckv_share: bool = False  # CFG negative branch reuses the positive branch's condition K/V (needs ckv)
    cfg_reuse_from: str = "" # int K: from step K the negative-prompt branch reuses its last prediction (needs ckv forward)
    low_steps: str = ""      # engine/loop.py: int K, first K steps at half resolution ("0": own loop, full res)
    low_area: str = ""       # area fraction of the low-resolution phase (default 0.25 = half width and height)
    own_cache: str = ""      # "rdt:warmup:max_consecutive": engine/ckv.py first-block residual cache (works with ckv)
    cudagraph: bool = False  # engine/graphs.py: whole-transformer CUDA graph per shape/precision (no step cache)
    fused: bool = False    # engine/processor.py: fused QKV GEMMs + own attention call (attn: cudnn|flash|sage2|sage3)


class FP8Linear(nn.Module):
    """y = x @ W^T + b with W in e4m3 (per-out-channel scale) and x quantized per token on the fly."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        w = lin.weight.detach().float()
        ws = (w.abs().amax(dim=1, keepdim=True) / FP8_MAX).clamp(min=1e-12)       # [N,1]
        self.register_buffer("w8", (w / ws).to(FP8).contiguous())                 # [N,K] row-major; .t() is col-major
        self.register_buffer("ws", ws.t().contiguous())                            # [1,N]
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.detach().to(torch.bfloat16), requires_grad=False)
        self.in_features, self.out_features = lin.in_features, lin.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        m = x2.shape[0]
        pad = (-m) % 16                      # _scaled_mm wants 16-aligned dims (text stream has odd lengths)
        if pad:
            x2 = torch.nn.functional.pad(x2, (0, 0, 0, pad))
        xs = (x2.abs().amax(dim=1, keepdim=True).float() / FP8_MAX).clamp(min=1e-12)  # [M,1]
        x8 = (x2.float() / xs).to(FP8)
        y = torch._scaled_mm(x8, self.w8.t(), scale_a=xs, scale_b=self.ws, bias=self.bias,
                             out_dtype=torch.bfloat16)
        if pad:
            y = y[:m]
        return y.reshape(*shp[:-1], self.out_features)


BLOCK_LINEARS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "attn.add_q_proj", "attn.add_k_proj",
                 "attn.add_v_proj", "attn.to_add_out", "img_mlp.net.0.proj", "img_mlp.net.2",
                 "txt_mlp.net.0.proj", "txt_mlp.net.2")


MLP_LINEARS = ("img_mlp.net.0.proj", "img_mlp.net.2", "txt_mlp.net.0.proj", "txt_mlp.net.2")


def _swap(block: nn.Module, path: str, cls=None, **kw):
    parent_path, _, leaf = path.rpartition(".")
    parent = block.get_submodule(parent_path)
    old = getattr(parent, leaf) if not leaf.isdigit() else parent[int(leaf)]
    new = (cls or FP8Linear)(old, **kw)
    if leaf.isdigit():
        parent[int(leaf)] = new
    else:
        setattr(parent, leaf, new)
    del old


from engine.state import PREC  # noqa: E402  (flipped per denoising step; torch.compile guards on it)


def _group(path: str) -> str:
    if path.endswith("net.0.proj"):
        return "mlp_up"
    if path.endswith("net.2"):
        return "mlp_down"
    if path.endswith("qkv") or path.split(".")[-1] in ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj",
                                                        "add_v_proj"):
        return "qkv"
    return "out"


class SwitchLinear(nn.Module):
    """BF16 and FP8 copies of one linear; PREC["fp8"] picks the path. `early` (FastCfg.early8 / early8_blocks) keeps
    this linear FP8 in the BF16 steps too."""

    def __init__(self, lin: nn.Linear, group: str = "", bidx: int = -1):
        super().__init__()
        self.lin = lin
        self.f8 = FP8Linear(lin)
        self.group, self.block = group, bidx

        self.ga = self.gb = None     # guidance LoRA applied next to the BF16 copy while PREC["guide"] (attach_guide)
        self.early = False   # resolved once in load(): a bool guard, not a per-block int (60 recompiles)

    def use_fp8(self) -> bool:
        return PREC["fp8"] or self.early

    def forward(self, x):
        if self.use_fp8():
            return self.f8(x)
        y = self.lin(x)
        if PREC["guide"] and self.ga is not None:
            y = y + (x @ self.ga) @ self.gb
        return y


class GeluProj(nn.Module):
    """Replaces diffusers' GELU(approximate="tanh") module (proj + gelu). BF16 path: one cuBLASLt GEMM with the
    tanh-GELU epilogue; FP8 path: proj then gelu (fused into the FP8 activation quant by compile)."""

    def __init__(self, gelu_mod):
        super().__init__()
        self.proj = gelu_mod.proj

    def forward(self, x):
        p = self.proj
        lin = p if isinstance(p, nn.Linear) else (p.lin if isinstance(p, SwitchLinear) and not p.use_fp8() else None)
        if lin is not None and not PREC["guide"]:
            shp = x.shape
            y = torch._addmm_activation(lin.bias, x.reshape(-1, shp[-1]), lin.weight.t(), use_gelu=True)
            return y.reshape(*shp[:-1], y.shape[-1])
        return torch.nn.functional.gelu(p(x), approximate="tanh")


def install_vae2d():
    """The Qwen-Image VAE is a causal 3D (video) VAE run on one frame. For a single frame with no temporal cache the
    causal front padding (kt - 1 zero frames) means only the last temporal kernel slice touches data, so the Conv3d
    equals a Conv2d with weight[:, :, -1] (same math, summation order aside). Temporal resample convs are already
    skipped by diffusers on the first frame."""
    import torch.nn.functional as F
    from diffusers.models.autoencoders import autoencoder_kl_qwenimage as q
    C = q.QwenImageCausalConv3d
    if getattr(C, "_angles_2d", False):
        return
    orig = C.forward

    def fwd(self, x, cache_x=None):
        kt = self.kernel_size[0]
        if x.shape[2] == 1 and cache_x is None and self._padding[4] == kt - 1 and self.stride[0] == 1:
            y = F.conv2d(x[:, :, 0], self.weight[:, :, -1], self.bias, stride=self.stride[1:],
                         padding=(self._padding[2], self._padding[0]), dilation=self.dilation[1:])
            return y.unsqueeze(2)
        return orig(self, x, cache_x)
    C.forward = fwd
    C._angles_2d = True


def install_gelu_epilogue(transformer):
    for blk in transformer.transformer_blocks:
        for mlp in (blk.img_mlp, blk.txt_mlp):
            mlp.net[0] = GeluProj(mlp.net[0])


FUSED_LINEARS = ("attn.img_qkv", "attn.txt_qkv", "attn.to_out.0", "attn.to_add_out") + MLP_LINEARS


def quantize_fp8(transformer, fp4: str = "", fused: bool = False, keep: frozenset = frozenset(),
                 switch: bool = False):
    from engine.kernels.nvfp4 import NVFP4Linear
    for bi, blk in enumerate(transformer.transformer_blocks):
        if bi in keep:
            continue
        for p in (FUSED_LINEARS if fused else BLOCK_LINEARS):
            use4 = fp4 == "all" or (fp4 == "mlp" and p in MLP_LINEARS)
            if switch and not use4:
                _swap(blk, p, SwitchLinear, group=_group(p), bidx=bi)
            else:
                _swap(blk, p, NVFP4Linear if use4 else None)
    torch.cuda.empty_cache()


@torch.no_grad()
def merge_student_fp8(transformer, student_dir: str, guide_dir: str = "", guide_merged: bool = True):
    """Hybrid presets: the BF16 copy of each SwitchLinear keeps the teacher's weights (CFG steps), the FP8 copy gets
    teacher + distilled LoRA (the jumps), so switching precision also switches the weights at no runtime cost.
    guide_dir: a one-pass guidance LoRA, merged into the BF16 copies afterwards, or (guide_merged False: the
    first steps still need the teacher's weights) kept as low-rank factors next to them."""
    from safetensors.torch import load_file
    def read(d):
        return load_file(f"{d}/pytorch_lora_weights.safetensors", device="cuda")
    sd = read(student_dir)

    def delta(bi, name, sd=sd):
        k = f"transformer.transformer_blocks.{bi}.{name}"
        return sd.pop(f"{k}.lora_B.weight").float() @ sd.pop(f"{k}.lora_A.weight").float()
    fused = {"attn.img_qkv": ("attn.to_q", "attn.to_k", "attn.to_v"),
             "attn.txt_qkv": ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj")}
    for bi, blk in enumerate(transformer.transformer_blocks):
        for p in FUSED_LINEARS:
            sw = blk.get_submodule(p)
            w = sw.lin.weight.float() + torch.cat([delta(bi, n) for n in fused.get(p, (p,))], 0)
            tmp = nn.Linear(sw.lin.in_features, sw.lin.out_features, bias=sw.lin.bias is not None, device="cuda",
                            dtype=sw.lin.weight.dtype)
            tmp.weight.copy_(w)
            if sw.lin.bias is not None:
                tmp.bias.copy_(sw.lin.bias)
            sw.f8 = FP8Linear(tmp)
    assert not sd, f"unused LoRA keys: {list(sd)[:3]}"
    if guide_dir:
        sd = read(guide_dir)
        for bi, blk in enumerate(transformer.transformer_blocks):
            for p in FUSED_LINEARS:
                if not guide_merged:
                    ks = [f"transformer.transformer_blocks.{bi}.{n}" for n in fused.get(p, (p,))]
                    sw = blk.get_submodule(p)
                    sw.ga = torch.cat([sd.pop(f"{k}.lora_A.weight") for k in ks], 0).t().contiguous().to(sw.lin.weight)
                    sw.gb = torch.block_diag(*[sd.pop(f"{k}.lora_B.weight").float() for k in ks]).t().contiguous().to(
                        sw.lin.weight)
                    continue
                w = blk.get_submodule(p).lin.weight
                w.copy_(w.float() + torch.cat([delta(bi, n, sd) for n in fused.get(p, (p,))], 0))
        assert not sd, f"unused LoRA keys: {list(sd)[:3]}"
    torch.cuda.empty_cache()


def _patch_nomask(transformer):
    orig = transformer.forward

    def fwd(*a, **k):
        m = k.get("encoder_hidden_states_mask")
        if m is not None and bool(m.all()):
            k["encoder_hidden_states_mask"] = None
        return orig(*a, **k)
    transformer.forward = fwd


def load(preset: ref.Preset, cfg: FastCfg = FastCfg()):  # noqa: C901
    hybrid_student = preset.student if preset.cfg_until else ""
    pipe = ref.load(dataclasses.replace(preset, student="") if hybrid_student else preset)
    tr = pipe.transformer
    if cfg.fused:
        from engine import processor
        processor.install(tr)
        processor.ATTN_IMPL["name"] = {"_native_cudnn": "cudnn", "_native_flash": "flash"}.get(cfg.attn, cfg.attn)
        PREC["late_attn"] = cfg.late_attn
    if cfg.fp8 or cfg.fp4:
        keep = frozenset(int(i) for i in cfg.bf16_blocks.split(".") if i)
        quantize_fp8(tr, cfg.fp4, cfg.fused, keep, switch=bool(cfg.fp8_from_step))
    if hybrid_student:
        assert cfg.fused and cfg.fp8_from_step == str(preset.cfg_until), "student weights live in the FP8 copies"
        merge_student_fp8(tr, hybrid_student, preset.guide, preset.guide_from == 0)
    lo, _, hi = (cfg.early8_blocks or "0-1000").partition("-")
    groups = set(filter(None, cfg.early8.split(".")))
    for m in tr.modules():
        if isinstance(m, SwitchLinear):
            m.early = m.group in groups and int(lo) <= m.block < int(hi)
    own = bool(cfg.ckv or cfg.own_cache or cfg.cfg_reuse_from)
    if own:
        assert cfg.fused and not cfg.cache, "engine/ckv.py forwards need the fused processor and no cache-dit"
        from engine import ckv as _ckv
        _ckv.install(tr, int(cfg.ckv or 0), cfg.own_cache, cfg.ckv_share, int(cfg.cfg_reuse_from or 0))
    if cfg.fp8_from_step or own:
        k = int(cfg.fp8_from_step) if cfg.fp8_from_step else None

        def step_cb(_pipe, i, _t, kw):
            if k is not None:
                PREC["fp8"] = (i + 1) >= k      # called after step i: sets the precision of step i + 1
            if own:
                _ckv.on_step_end(i)
            return kw

        def step_reset():
            if k is not None:
                PREC["fp8"] = k <= 0
            if own:
                _ckv.reset()
        pipe._angles_step_cb = step_cb
        pipe._angles_step_reset = step_reset
    if cfg.gelu_epi:
        install_gelu_epilogue(tr)        # after quantization: wraps whatever proj module is there
    if cfg.qkv_kernel:
        from engine import processor as _pr
        _pr.QKV_KERNEL["on"] = True
    if cfg.attn and not cfg.fused:
        tr.set_attention_backend(cfg.attn)
    if cfg.cudagraph and not cfg.cache:
        from engine import graphs
        graphs.install(tr)               # inside the nomask wrapper: its mask check syncs, outside the capture
    if cfg.nomask:
        _patch_nomask(tr)
    if cfg.vae2d:
        install_vae2d()
    if cfg.vae_compile:
        v = pipe.vae
        v.encoder = torch.compile(v.encoder, dynamic=False)
        v.decoder = torch.compile(v.decoder, dynamic=False)
    if cfg.te_compile:
        lm = pipe.text_encoder.model.language_model
        pipe.text_encoder.model.language_model = torch.compile(lm, dynamic=not cfg.te_static)
    if cfg.cache:
        import cache_dit
        from cache_dit import DBCacheConfig, TaylorSeerCalibratorConfig
        d = {"dbc_l": dict(Fn=16, Bn=16, rdt=0.8, warmup=2, mc=1, mcc=1, ts=0, sep=False),
             # vLLM-Omni's image_edit example config (warm-up 4, rdt 0.24, no TaylorSeer)
             "dbc_v": dict(Fn=1, Bn=0, rdt=0.24, warmup=4, mc=-1, mcc=3, ts=0, sep=True),
             "dbc_vt": dict(Fn=1, Bn=0, rdt=0.24, warmup=4, mc=-1, mcc=3, ts=1, sep=True),   # + TaylorSeer o1
             "dbc": dict(Fn=1, Bn=0, rdt=0.12, warmup=8, mc=-1, mcc=3, ts=1, sep=True)}.get(
            cfg.cache, dict(Fn=1, Bn=0, rdt=0.12, warmup=0, mc=-1, mcc=-1, ts=1, sep=True))   # scm_* presets
        if cfg.cache_rdt:
            d["rdt"] = float(cfg.cache_rdt)
        if cfg.cache_warmup:
            d["warmup"] = int(cfg.cache_warmup)
        extra = {}
        if cfg.cache.startswith("scm_"):   # static step-computation mask: deterministic latency
            extra = dict(num_inference_steps=preset.steps, steps_computation_policy="static",
                         steps_computation_mask=cache_dit.steps_mask(total_steps=preset.steps,
                                                                     mask_policy=cfg.cache[4:]))
        cache_dit.enable_cache(pipe, cache_config=DBCacheConfig(
            Fn_compute_blocks=d["Fn"], Bn_compute_blocks=d["Bn"], residual_diff_threshold=d["rdt"],
            max_warmup_steps=d["warmup"], max_cached_steps=d["mc"], max_continuous_cached_steps=d["mcc"],
            enable_separate_cfg=d["sep"], **extra),
            calibrator_config=TaylorSeerCalibratorConfig(taylorseer_order=d["ts"]) if d["ts"] else None)
    if cfg.low_steps != "" or preset.student or preset.cfg_until:
        import functools

        from engine import loop
        pipe._angles_generate = functools.partial(
            loop.generate, low_steps=int(cfg.low_steps or 0), low_area=float(cfg.low_area or 0.25),
            sigmas_override=ref.student_sigmas(preset) if preset.student and not preset.cfg_until else None,
            cfg_until=preset.cfg_until)
    if cfg.compile:
        torch._dynamo.config.cache_size_limit = 64
        for blk in tr.transformer_blocks:
            blk.compile(dynamic=False, fullgraph=False)      # in place: module identity kept (cache-dit hooks)
    return pipe
