"""Reference pipeline: stock diffusers QwenImageEditPlusPipeline + the fal Multiple Angles LoRA, BF16.

This is the correctness oracle and the "stock" speed baseline. Every faster path is compared to its images.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass

import torch

BASE_ID = "Qwen/Qwen-Image-Edit-2511"
LORA_ID = "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA"
LORA_FILE = "qwen-image-edit-2511-multiple-angles-lora.safetensors"
# distilled LoRA checkpoints (modal_apps/distill_train.py): <dir>/<tag>/<step>/pytorch_lora_weights.safetensors
DISTILL_DIR = os.environ.get("ANGLES_DISTILL_DIR", "/data/distill/ckpt")
LORA_REV = "e3066224ab74263f4a5b6179cd1a3b0a15577e44"
LIGHTNING_ID = "lightx2v/Qwen-Image-Edit-2511-Lightning"


@dataclass(frozen=True)
class Preset:
    name: str
    steps: int
    true_cfg: float
    lora_scale: float = 1.0
    lightning: bool = False
    lightning_steps: int = 4            # which lightx2v Lightning LoRA: the 4-step or the 8-step one
    student_scale: float = 1.0          # 0 = control: the student's schedule without its trained weights
    cfg_until: int = 0                  # > 0: hybrid; this many teacher steps (CFG, no student), then 4-step jumps
    jumps: tuple = ()                   # hybrid: teacher steps covered by each jump (sum = steps - cfg_until); () = all 4
    guide: str = ""                     # hybrid: LoRA dir that gives the first steps' CFG velocity in one forward
    guide_from: int = 0                 # with guide: this many real CFG steps before it takes over
    student: str = ""                   # distilled few-step LoRA dir (modal_apps/distill_train.py), fused on top


PRESETS = {
    # fal's hosted endpoint defaults (fal-ai/qwen-image-edit-2511-multiple-angles): the parity target.
    "fal": Preset("fal", steps=28, true_cfg=4.5),
    # Qwen model-card defaults.
    "card": Preset("card", steps=40, true_cfg=4.0),
    # Few-step: lightx2v 4-step Lightning LoRA stacked with the angles LoRA, CFG-free. Quality to be gated.
    "lightning4": Preset("lightning4", steps=4, true_cfg=1.0, lightning=True),
    # Experimental: fal preset with 20 instead of 28 steps (judged against the 28-step reference).
    "fal20": Preset("fal20", steps=20, true_cfg=4.5),
    # Experimental: the 4-step Lightning LoRA run for 3 steps (judged against the 4-step reference).
    "lightning3": Preset("lightning3", steps=3, true_cfg=1.0, lightning=True),
    # lightx2v 8-step Lightning LoRA stacked with the angles LoRA, CFG-free (judged against the fal preset).
    "lightning8": Preset("lightning8", steps=8, true_cfg=1.0, lightning=True, lightning_steps=8),
}


class StageTimer:
    """CUDA-event timing of the text encoder, each transformer call, and the VAE via forward hooks."""

    def __init__(self, pipe):
        self.events: dict[str, list] = {"text_encoder": [], "transformer": [], "vae_encode": [], "vae_decode": []}
        self._h = []
        self._hook(pipe.text_encoder, "text_encoder")
        self._hook(pipe.transformer, "transformer")
        vae = pipe.vae
        for attr, key in (("encode", "vae_encode"), ("decode", "vae_decode")):
            orig = getattr(vae, attr)

            def wrapped(*a, _orig=orig, _key=key, **k):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                out = _orig(*a, **k)
                e.record()
                self.events[_key].append((s, e))
                return out
            setattr(vae, attr, wrapped)

    def _hook(self, mod, key):
        st = {}

        def pre(_m, _a):
            st["s"] = torch.cuda.Event(enable_timing=True)
            st["s"].record()

        def post(_m, _a, _o):
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            self.events[key].append((st["s"], e))
        self._h += [mod.register_forward_pre_hook(pre), mod.register_forward_hook(post)]

    def reset(self):
        for v in self.events.values():
            v.clear()

    def summary(self) -> dict:
        torch.cuda.synchronize()
        out = {}
        for k, v in self.events.items():
            ms = [s.elapsed_time(e) for s, e in v]
            out[k] = {"calls": len(ms), "total_ms": round(sum(ms), 2),
                      "mean_ms": round(sum(ms) / len(ms), 2) if ms else None}
        return out


def preset(name: str) -> Preset:
    """PRESETS[name], or a distilled student: "student-<tag>-<step>" -> the checkpoint saved by distill_train.py on the
    data volume (sampled with its own sigma schedule through engine/loop.py)."""
    if name.startswith("hybrid-"):
        # "hybrid-<tag>-<step>-h<H>[j<a.b.c...>]" (jump sizes; default all 4), or "hybrid-off-x-h<H>" (no LoRA)
        # optional "-g<tag>.<step>": one-pass guidance LoRA for the first H steps (no CFG anywhere)
        _, tag, step, h, *g = name.split("-")
        # "-g<tag>.<step>.<G>": real CFG for the first G steps, the guidance LoRA from step G to H
        gt, gs, gf = (g[0][1:].split(".") + ["0"])[:3] if g else ("", "", "0")
        guide = f"{DISTILL_DIR}/{gt}/{gs}" if g else ""
        h, _, j = h[1:].partition("j")
        h, jumps = int(h), tuple(int(x) for x in j.split(".") if x)
        off = tag == "off"
        return Preset(name, steps=28, true_cfg=4.5, cfg_until=h, jumps=jumps, student_scale=0.0 if off else 1.0, guide=guide, guide_from=int(gf),
                      student="" if off else f"{DISTILL_DIR}/{tag}/{step}")
    if name.startswith("student-"):
        _, tag, step, *off = name.split("-")          # "student-<tag>-<step>-off": control without the LoRA
        d = f"{DISTILL_DIR}/{tag}/{step}"
        import json
        n = len(json.load(open(f"{d}/meta.json"))["sigmas"]) - 1
        return Preset(name, steps=n, true_cfg=1.0, student=d, student_scale=0.0 if off else 1.0)
    return PRESETS[name]


def student_sigmas(p: Preset) -> list:
    import json
    return json.load(open(f"{p.student}/meta.json"))["sigmas"]


def load(preset: Preset, device: str = "cuda"):
    from diffusers import QwenImageEditPlusPipeline

    pipe = QwenImageEditPlusPipeline.from_pretrained(BASE_ID, torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(LORA_ID, weight_name=LORA_FILE, revision=LORA_REV, adapter_name="angles")
    names, scales = ["angles"], [preset.lora_scale]
    if preset.lightning:
        import math

        from diffusers import FlowMatchEulerDiscreteScheduler
        pipe.load_lora_weights(LIGHTNING_ID, adapter_name="lightning",
                               weight_name=f"Qwen-Image-Edit-2511-Lightning-{preset.lightning_steps}steps-V1.0-bf16.safetensors")
        names.append("lightning")
        scales.append(1.0)
        # Scheduler from ModelTC/Qwen-Image-Lightning generate_with_diffusers.py.
        pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config({
            "base_image_seq_len": 256, "base_shift": math.log(3), "invert_sigmas": False,
            "max_image_seq_len": 8192, "max_shift": math.log(3), "num_train_timesteps": 1000,
            "shift": 1.0, "shift_terminal": None, "stochastic_sampling": False, "time_shift_type": "exponential",
            "use_beta_sigmas": False, "use_dynamic_shifting": True, "use_exponential_sigmas": False,
            "use_karras_sigmas": False})
    pipe.set_adapters(names, adapter_weights=scales)
    pipe.fuse_lora(adapter_names=names, lora_scale=1.0)
    pipe.unload_lora_weights()
    if preset.student and preset.student_scale:
        pipe.load_lora_weights(preset.student, weight_name="pytorch_lora_weights.safetensors", adapter_name="student")
        if not preset.cfg_until:
            pipe.fuse_lora(adapter_names=["student"], lora_scale=preset.student_scale)
            pipe.unload_lora_weights()      # hybrid keeps it unfused: off for the teacher steps, on for the jumps
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate(pipe, preset: Preset, image, prompt: str, seed: int):
    own = getattr(pipe, "_angles_generate", None)       # engine/loop.py (low-resolution composition phase)
    if own is not None:
        return own(pipe, preset, image, prompt, seed)
    if preset.cfg_until:
        from engine import loop
        return loop.generate(pipe, preset, image, prompt, seed, cfg_until=preset.cfg_until)
    if preset.student:
        from engine import loop
        return loop.generate(pipe, preset, image, prompt, seed, sigmas_override=student_sigmas(preset))
    g = torch.Generator(device="cuda").manual_seed(seed)
    extra = {}
    if getattr(pipe, "_angles_step_cb", None) is not None:      # engine/fast.py per-step precision switch
        pipe._angles_step_reset()
        extra["callback_on_step_end"] = pipe._angles_step_cb
    return pipe(image=[image], prompt=prompt, negative_prompt=" ", true_cfg_scale=preset.true_cfg,
                guidance_scale=1.0, num_inference_steps=preset.steps, generator=g, num_images_per_prompt=1,
                **extra).images[0]


def timed_generate(pipe, timer: StageTimer, preset: Preset, image, prompt: str, seed: int):
    timer.reset()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    img = generate(pipe, preset, image, prompt, seed)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    return img, {"wall_s": round(wall, 3), "stages": timer.summary(), "preset": asdict(preset)}
