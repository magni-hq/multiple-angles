"""Public engine API.

    from engine.api import Engine
    eng = Engine("fast")      # "exact" | "balanced" | "fast" | "turbo" | "turbo-max"; loads, compiles, pre-warms
    img = eng.generate(pil_image, azimuth=90, elevation=30, distance=1.0, seed=0)

Modes (settings and measured numbers in README.md / CHANGELOG.md):
  exact : fal preset (28 steps, true CFG 4.5), BF16 math, fused QKV + cuDNN attention + compile.
  balanced : fal preset, BF16 for the first 12 denoising steps (composition / pose), FP8 linears afterwards,
          DBCache step caching (F1B0, rdt 0.16, warm-up 8, <= 3 consecutive cached steps, TaylorSeer o1).
  fast  : as balanced with a more aggressive cache (F1B0, rdt 0.24, warm-up 4, <= 3 consecutive, no TaylorSeer).
  turbo : 4-step Lightning LoRA stacked with the angles LoRA, CFG off; step 1 in BF16 (composition/pose), steps 2-4
          FP8 linears + SageAttention 2; compiled VAE + text encoder.
  turbo-max : turbo + cache-dit's Lightning preset (F16B16, rdt 0.8, one cached step).

Compiled graphs are specialised per text length; every prompt length of the 96-pose grammar is warmed at start-up,
so no request pays a compile. A new input aspect ratio (other than the warmed one) compiles once on first use.
"""

from __future__ import annotations

import time

from PIL import Image

from engine import fast, ref
from engine.prompts import all_poses, pose_prompt

MODES = {
    "exact": ("fal", fast.FastCfg(fp8=False, fused=True, qkv_kernel=True, gelu_epi=True, vae_compile=True, vae2d=True)),
    "balanced": ("fal", fast.FastCfg(fused=True, qkv_kernel=True, gelu_epi=True, fp8_from_step="12", cache="dbc",
                                     cache_rdt="0.16", vae_compile=True, vae2d=True)),
    # fast: measured config without the joint-QKV kernel / GELU epilogue: with them, the cache's residual check
    # skipped fewer steps on these inputs (11.17 vs 10.55 s, same quality); cache hits depend on exact numerics.
    "fast": ("fal", fast.FastCfg(fused=True, fp8_from_step="12", cache="dbc_v", vae_compile=True, vae2d=True)),
    "turbo": ("lightning4", fast.FastCfg(fused=True, qkv_kernel=True, gelu_epi=True, fp8_from_step="1",
                                         late_attn="sage2", vae_compile=True, vae2d=True, te_compile=True)),
    "turbo-max": ("lightning4", fast.FastCfg(fused=True, qkv_kernel=True, gelu_epi=True, fp8_from_step="1",
                                             late_attn="sage2", vae_compile=True, vae2d=True, te_compile=True, cache="dbc_l")),
}


class Engine:
    def __init__(self, mode: str = "fast", warm_size: tuple[int, int] = (1024, 1024), prewarm: bool = True):
        preset_name, cfg = MODES[mode]
        self.mode, self.preset, self.cfg = mode, ref.PRESETS[preset_name], cfg
        t0 = time.perf_counter()
        self.pipe = fast.load(self.preset, cfg)
        self.load_s = time.perf_counter() - t0
        self.warm_s = 0.0
        if prewarm:
            self.prewarm(warm_size)

    def prewarm(self, size: tuple[int, int] = (1024, 1024)) -> list[str]:
        """Run one request per distinct tokenized prompt length of the 96-pose grammar."""
        tok = self.pipe.tokenizer
        by_len: dict[int, str] = {}
        for pose in all_poses():
            p = pose_prompt(*pose)
            by_len.setdefault(len(tok(p).input_ids), p)
        # A textured synthetic subject (a flat image never triggers step-cache hits, so the cached-step code path
        # would compile on the first real request).
        import numpy as np
        rng = np.random.default_rng(0)
        h, w = size[1], size[0]
        yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
        base = np.stack([np.sin(6 * xx + 3 * yy), np.cos(5 * yy - 2 * xx), np.sin(4 * (xx + yy))], -1)
        blob = np.exp(-(((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / 0.05))[..., None]
        arr = (0.5 + 0.25 * base * blob + 0.05 * rng.standard_normal((h, w, 3))) * 255
        img = Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))
        t0 = time.perf_counter()
        for p in by_len.values():
            ref.generate(self.pipe, self.preset, img, p, seed=0)
        for k, p in enumerate(list(by_len.values())[:3]):     # a few more seeds: exercise cached-step paths
            ref.generate(self.pipe, self.preset, img, p, seed=k + 1)
        self.warm_s = time.perf_counter() - t0
        return list(by_len.values())

    def generate(self, image: Image.Image, azimuth: int = 0, elevation: int = 0, distance: float = 1.0,
                 seed: int = 0) -> Image.Image:
        return ref.generate(self.pipe, self.preset, image.convert("RGB"), pose_prompt(azimuth, elevation, distance),
                            seed)
