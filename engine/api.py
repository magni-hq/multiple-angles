"""Public engine API.

    from engine.api import Engine
    eng = Engine("turbo-max")      # "exact" | "quality" | "balanced" | "fast" | "fast-max" | "turbo" | "turbo-max"
    img = eng.generate(pil_image, azimuth=90, elevation=30, distance=1.0, seed=0)

Modes (settings and measured numbers in docs/results.md / CHANGELOG.md):
  exact : fal preset (28 steps, true CFG 4.5), BF16 math, fused QKV + cuDNN attention + compile.
  quality : fal preset, BF16 math; condition-image K/V reuse from step 13 (engine/ckv.py) and a first-block residual
          step cache (rdt 0.14, warm-up 8, <= 3 consecutive cached steps).
  balanced : fal preset, BF16 for the first 12 denoising steps (composition / pose), FP8 linears afterwards; K/V reuse
          from step 13; step cache (rdt 0.20, warm-up 4, <= 3 consecutive).
  fast  : 6 fal-preset steps (BF16, true CFG 4.5) decide composition and pose; 6 jumps (2, then 4 teacher steps each)
          without CFG finish the image with a LoRA distilled from the fal preset (modal_apps/distill_train.py), FP8
          linears + SageAttention 2, condition K/V reuse from the second jump. 18 forwards instead of 56, no step cache.
  fast-max : as fast with 5 fal-preset steps and jumps of 3, then 4 (16 forwards).
          Both need the distilled LoRA under $ANGLES_DISTILL_DIR (default /data/distill/ckpt, the Modal volume).
  turbo : 4-step Lightning LoRA stacked with the angles LoRA, CFG off; step 1 in BF16 (composition/pose), steps 2-4
          FP8 linears + SageAttention 2; step 4 reuses the condition-image K/V of step 3; compiled VAE + text encoder.
  turbo-max : turbo + condition-image K/V reuse in steps 3-4 (engine/ckv.py: only the noisy image and text tokens
          run through the blocks, attending to the condition K/V recorded in step 2), and the MLP linears of the BF16
          first step in FP8 too (attention projections and attention stay BF16 / cuDNN there).

Compiled graphs are specialised per text length and image token count; every prompt length of the 96-pose grammar is
warmed at start-up for each size in `warm_sizes` (default: square). An input whose ~1 MP resize gives a size that was
not warmed compiles once on first use (minutes); pass `warm_sizes=Engine.COMMON_SIZES` to warm common aspect ratios.
"""

from __future__ import annotations

import time

from PIL import Image

from engine import fast, ref
from engine.prompts import all_poses, pose_prompt

_HYBRID = dict(fused=True, qkv_kernel=True, gelu_epi=True, late_attn="sage2", vae_compile=True, vae2d=True,
               te_compile=True, te_static=True)

MODES = {
    "exact": ("fal", fast.FastCfg(fp8=False, fused=True, qkv_kernel=True, gelu_epi=True, vae_compile=True, vae2d=True)),
    "quality": ("fal", fast.FastCfg(fp8=False, fused=True, qkv_kernel=True, gelu_epi=True, own_cache="0.14:8:3",
                                    ckv="12", vae_compile=True, vae2d=True)),
    "balanced": ("fal", fast.FastCfg(fused=True, fp8_from_step="12", own_cache="0.20:4:3", ckv="12",
                                     vae_compile=True, vae2d=True)),
    "fast": ("hybrid-h4r64-step3000-h6j2.4.4.4.4.4", fast.FastCfg(fp8_from_step="6", ckv="7", **_HYBRID)),
    "fast-max": ("hybrid-h4r64-step3000-h5j3.4.4.4.4.4", fast.FastCfg(fp8_from_step="5", ckv="6", **_HYBRID)),
    "turbo": ("lightning4", fast.FastCfg(fused=True, qkv_kernel=True, gelu_epi=True, fp8_from_step="1",
                                         late_attn="sage2", vae_compile=True, vae2d=True, te_compile=True, te_static=True,
                                         ckv="3")),
    "turbo-max": ("lightning4", fast.FastCfg(fused=True, qkv_kernel=True, gelu_epi=True, fp8_from_step="1",
                                             late_attn="sage2", vae_compile=True, vae2d=True, te_compile=True,
                                             te_static=True, ckv="2", early8="mlp_up.mlp_down")),
}


class Engine:
    """One Engine per process: the per-step precision flag and attention-kernel choice are module-level state
    (engine/state.py, engine/processor.py) read inside compiled graphs. `modal_apps/serve.py` runs one mode per
    container."""

    _instances = 0
    # aspect ratios a deployment may want warm (the pipeline resizes inputs to ~1 MP keeping aspect, and compiled
    # graphs are specialised on the resulting token count)
    COMMON_SIZES = ((1024, 1024), (1184, 880), (880, 1184), (1344, 768), (768, 1344), (1248, 832), (832, 1248))

    def __init__(self, mode: str = "turbo-max", warm_sizes: tuple = ((1024, 1024),), prewarm: bool = True):
        if Engine._instances:
            raise RuntimeError("one Engine per process (shared per-step precision state); start another process")
        if mode in ("fast", "fast-max"):
            from pathlib import Path
            checkpoint = Path(ref.DISTILL_DIR) / "h4r64" / "step3000"
            if not all((checkpoint / f).is_file() for f in ("meta.json", "pytorch_lora_weights.safetensors")):
                raise FileNotFoundError(
                    f"{mode} requires a locally trained LoRA at {checkpoint}. "
                    "Use turbo-max for public weights or follow docs/running.md to train it."
                )
        Engine._instances += 1
        preset_name, cfg = MODES[mode]
        self.mode, self.preset, self.cfg = mode, ref.preset(preset_name), cfg
        t0 = time.perf_counter()
        self.pipe = fast.load(self.preset, cfg)
        self.load_s = time.perf_counter() - t0
        self.warm_s = 0.0
        if prewarm:
            for sz in warm_sizes:
                self.prewarm(sz)

    def prewarm(self, size: tuple[int, int] = (1024, 1024)) -> list[str]:
        """Run one request per distinct *encoded* text length of the 96-pose grammar. The length that matters is the
        text encoder's output (prompt inside the chat template, with the condition image): BPE merges at the
        template boundary make it differ from the raw prompt's token count."""
        # A textured synthetic subject (a flat image never triggers step-cache hits, so the cached-step code path
        # would compile on the first real request).
        import numpy as np
        import torch
        from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import CONDITION_IMAGE_SIZE, calculate_dimensions
        rng = np.random.default_rng(0)
        h, w = size[1], size[0]
        yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
        base = np.stack([np.sin(6 * xx + 3 * yy), np.cos(5 * yy - 2 * xx), np.sin(4 * (xx + yy))], -1)
        blob = np.exp(-(((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / 0.05))[..., None]
        arr = (0.5 + 0.25 * base * blob + 0.05 * rng.standard_normal((h, w, 3))) * 255
        img = Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))
        cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, w / h)
        cond = self.pipe.image_processor.resize(img, ch, cw)
        by_len: dict[int, str] = {}
        with torch.no_grad():
            for pose in all_poses():
                p = pose_prompt(*pose)
                emb, _ = self.pipe.encode_prompt(image=[cond], prompt=p, device="cuda")
                by_len.setdefault(int(emb.shape[1]), p)
        self.warm_lengths = sorted(by_len)
        t0 = time.perf_counter()
        for p in by_len.values():
            ref.generate(self.pipe, self.preset, img, p, seed=0)
        # Self-validating warm-up: torch.compile's guards on the per-step precision flag do not always produce every
        # (text length x precision) variant on the first pass, so re-run each length until none is slow.
        prompts = list(by_len.values())
        self.warm_rounds = []
        for rnd in range(4):
            times = {}
            for k, p in enumerate(prompts):
                torch.cuda.synchronize()
                t = time.perf_counter()
                ref.generate(self.pipe, self.preset, img, p, seed=rnd * 100 + k + 1)
                torch.cuda.synchronize()
                times[p] = time.perf_counter() - t
            best = min(times.values())
            slow = [p for p, v in times.items() if v > 1.25 * best]
            self.warm_rounds.append({"best_s": round(best, 3), "max_s": round(max(times.values()), 3),
                                     "slow": len(slow)})
            if rnd >= 1 and not slow:          # at least two full rounds: round 1 can be uniformly slow
                break
            if rnd >= 1:
                prompts = slow + [prompts[0]]
        self.warm_s += time.perf_counter() - t0
        import gc                                   # keep compiled-graph objects out of future GC passes
        gc.collect()
        gc.freeze()
        return list(by_len.values())

    def generate(self, image: Image.Image, azimuth: int = 0, elevation: int = 0, distance: float = 1.0,
                 seed: int = 0) -> Image.Image:
        return ref.generate(self.pipe, self.preset, image.convert("RGB"), pose_prompt(azimuth, elevation, distance),
                            seed)
