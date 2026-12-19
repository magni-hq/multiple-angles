"""Own denoising loop for QwenImageEditPlusPipeline with an optional low-resolution composition phase.

The first `low_steps` denoising steps run at half the output size (and with the condition image encoded at half
size): about a quarter of the image tokens. Pose and layout are coarse structure decided in these steps. At the switch
the clean-image estimate x0 = x - sigma * v of the last low-resolution step is upsampled and re-noised to the next
noise level with the full-resolution noise of the same seed (the noise the reference run starts from), and the
remaining steps run at full resolution. low_steps = 0 reproduces the stock pipeline (same calls, same order).

Per-step engine state (engine/state.py precision flag, engine/ckv.py step counter) is driven from here through the
pipeline's `_angles_step_reset` / `_angles_step_cb` hooks, as with the stock pipeline's callback.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
    CONDITION_IMAGE_SIZE,
    VAE_IMAGE_SIZE,
    calculate_dimensions,
    calculate_shift,
    retrieve_timesteps,
)

from engine.state import PREC


def _unpack(lat, h, w, c):
    """packed [B, (h/2)(w/2), 4c] -> [B, c, 1, h, w] (h, w in latent pixels)."""
    b = lat.shape[0]
    return lat.view(b, h // 2, w // 2, c, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(b, c, 1, h, w)


def _pack(lat, h, w, c):
    b = lat.shape[0]
    return lat.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 2) * (w // 2), c * 4)


def _resize(lat5, h, w, mode):
    x = lat5[:, :, 0].float()
    y = F.interpolate(x, size=(h, w), mode=mode, **({"align_corners": False} if mode == "bilinear" else {}))
    return y.unsqueeze(2)


def hybrid_steps(n: int, cfg_until: int, jumps: tuple = ()) -> list[int]:
    """Indices into the n-step sigma schedule visited by the hybrid sampler."""
    idx = list(range(cfg_until + 1))
    if not jumps:
        return idx[:-1] + list(range(cfg_until, n, 4)) + [n]
    for j in jumps:
        idx.append(idx[-1] + j)
    assert idx[-1] == n, f"jumps {jumps} after step {cfg_until} end at {idx[-1]}, not {n}"
    return idx


@torch.no_grad()
def generate(pipe, preset, image, prompt: str, seed: int, low_steps: int = 0, low_area: float = 0.25,
             up_mode: str = "bilinear", capture: tuple = (), sigmas_override: list | None = None,
             cfg_until: int = 0):
    """capture: step indices k whose latents (before step k; k = steps means the final latents) are returned with the
    conditioning, as (image, record) - the teacher side of distill/. sigmas_override: an explicit, already shifted
    sigma schedule ending in 0 (Euler steps between consecutive values) - the student side.
    cfg_until: H > 0 runs the preset's own first H steps with CFG, then covers the rest in jumps of preset.jumps steps
    (default 4 each) without CFG (with the distilled LoRA switched on, if one is loaded)."""
    dev = pipe._execution_device
    sf = pipe.vae_scale_factor
    c = pipe.transformer.config.in_channels // 4
    W0, H0 = image.size
    cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, W0 / H0)
    vw, vh = calculate_dimensions(VAE_IMAGE_SIZE, W0 / H0)
    cond_img = pipe.image_processor.resize(image, ch, cw)
    width, height = vw, vh                      # output size = condition VAE size (pipeline default)

    guide = getattr(preset, "guide", "")
    cfg = preset.true_cfg > 1 and not (guide and preset.guide_from == 0)
    pe, pm = pipe.encode_prompt(image=[cond_img], prompt=prompt, device=dev)
    if cfg:
        ne, nm = pipe.encode_prompt(image=[cond_img], prompt=" ", device=dev)

    def latents_for(w_px, h_px):
        img_t = pipe.image_processor.preprocess(image, h_px, w_px).unsqueeze(2).to(dev, pe.dtype)
        il = pipe._encode_vae_image(img_t, generator=None)
        hh, ww = il.shape[3:]
        return pipe._pack_latents(il, 1, c, hh, ww), (1, hh // 2, ww // 2)

    H, Wl = 2 * (height // (sf * 2)), 2 * (width // (sf * 2))       # full latent size
    g = torch.Generator(device=dev).manual_seed(seed)
    noise5 = torch.randn((1, 1, c, H, Wl), generator=g, device=dev, dtype=pe.dtype)   # as prepare_latents
    full_noise = pipe._pack_latents(noise5, 1, c, H, Wl)
    img_lat_full, cshape_full = latents_for(vw, vh)
    shapes_full = [[(1, H // 2, Wl // 2), cshape_full]]

    sigmas = np.linspace(1.0, 1 / preset.steps, preset.steps)
    sc = pipe.scheduler.config
    mu = calculate_shift(full_noise.shape[1], sc.get("base_image_seq_len", 256), sc.get("max_image_seq_len", 4096),
                         sc.get("base_shift", 0.5), sc.get("max_shift", 1.15))
    if sigmas_override is not None:
        sig = torch.tensor(sigmas_override, dtype=torch.float32, device=dev)
        timesteps = sig[:-1] * 1000
    else:
        timesteps, _ = retrieve_timesteps(pipe.scheduler, preset.steps, dev, sigmas=sigmas, mu=mu)
        pipe.scheduler.set_begin_index(0)
        sig = pipe.scheduler.sigmas.float()
    if cfg_until:
        n_t = preset.steps
        sig = sig[hybrid_steps(n_t, cfg_until, preset.jumps)].to(dev)
        timesteps = sig[:-1] * 1000
        sigmas_override = sig
        peft_student = bool(preset.student) and getattr(pipe, "_angles_generate", None) is None
        if peft_student:
            pipe.disable_lora()
    rec = {}

    if low_steps > 0:
        lw, lh = calculate_dimensions(VAE_IMAGE_SIZE * low_area, W0 / H0)
        h, wl = 2 * (lh // (sf * 2)), 2 * (lw // (sf * 2))
        img_lat, cshape = latents_for(lw, lh)
        n5 = noise5.permute(0, 2, 1, 3, 4)                           # [1, c, 1, H, W]
        low5 = _resize(n5, h, wl, "area") * math.sqrt((H * Wl) / (h * wl))   # keep unit variance
        latents = _pack(low5.to(pe.dtype), h, wl, c)
        shapes = [[(1, h // 2, wl // 2), cshape]]
    else:
        latents, img_lat, shapes = full_noise, img_lat_full, shapes_full

    reset = getattr(pipe, "_angles_step_reset", None)
    cb = getattr(pipe, "_angles_step_cb", None)
    if reset:
        reset()
    tr = pipe.transformer
    for i, t in enumerate(timesteps):
        if guide and preset.guide_from:                  # guide_from = 0: the LoRA is merged into the BF16 copies
            cfg = i < preset.guide_from
            PREC["guide"] = preset.guide_from <= i < cfg_until
        if cfg_until and i == cfg_until:
            cfg = False
            if peft_student:
                pipe.enable_lora()
        if i in capture:
            rec[i] = latents.detach().to(torch.bfloat16).cpu()
        x_in = torch.cat([latents, img_lat], dim=1)
        ts = t.expand(1).to(latents.dtype) / 1000
        v = tr(hidden_states=x_in, timestep=ts, guidance=None, encoder_hidden_states_mask=pm,
               encoder_hidden_states=pe, img_shapes=shapes, attention_kwargs={}, return_dict=False)[0]
        v = v[:, :latents.size(1)]
        if cfg:
            nv = tr(hidden_states=x_in, timestep=ts, guidance=None, encoder_hidden_states_mask=nm,
                    encoder_hidden_states=ne, img_shapes=shapes, attention_kwargs={}, return_dict=False)[0]
            nv = nv[:, :latents.size(1)]
            comb = nv + preset.true_cfg * (v - nv)
            v = comb * (torch.norm(v, dim=-1, keepdim=True) / torch.norm(comb, dim=-1, keepdim=True))
        if low_steps > 0 and i == low_steps - 1:
            s_now = pipe.scheduler.sigmas[i].float()
            s_next = pipe.scheduler.sigmas[i + 1].float()
            x0 = latents.float() - s_now * v.float()
            pipe.scheduler.step(v, t, latents, return_dict=False)      # keep the scheduler's step index in sync
            x0_up = _pack(_resize(_unpack(x0, h, wl, c), H, Wl, up_mode), H, Wl, c)
            latents = ((1 - s_next) * x0_up + s_next * full_noise.float()).to(pe.dtype)
            img_lat, shapes = img_lat_full, shapes_full
        elif sigmas_override is not None:
            latents = (latents.float() + (sig[i + 1] - sig[i]) * v.float()).to(latents.dtype)
        else:
            latents = pipe.scheduler.step(v, t, latents, return_dict=False)[0]
        if cb:
            cb(pipe, i, t, {})

    lat = pipe._unpack_latents(latents, height, width, sf).to(pipe.vae.dtype)
    mean = torch.tensor(pipe.vae.config.latents_mean).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(lat)
    inv_std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(lat)
    img = pipe.vae.decode(lat / inv_std + mean, return_dict=False)[0][:, :, 0]
    out = pipe.image_processor.postprocess(img, output_type="pil")[0]
    if capture:
        if len(timesteps) in capture:
            rec[len(timesteps)] = latents.detach().to(torch.bfloat16).cpu()
        return out, {"states": rec, "sigmas": sig.cpu(), "pe": pe.detach().cpu(), "img_lat": img_lat_full.detach().cpu(),
                     "shapes": shapes_full}
    return out
