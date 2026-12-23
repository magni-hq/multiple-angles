"""Condition-image K/V reuse across denoising steps.

Qwen-Image-Edit runs the condition image's latent tokens (as many as the output's: ~4.1k of ~8.4k joint tokens at
1 MP) through every block at every step. With `zero_cond_t` they are modulated with t = 0 (a clean image) and change
only through joint attention to the noisy tokens. This records each block's condition K/V (after QK-norm + RoPE) in
the early, full-sequence steps and, from step `from_step` on, runs only the noisy image + text tokens through the
blocks, attending to the recorded condition K/V. Linears, norms and attention queries then cover roughly half the
tokens. An approximation: quality is measured, not assumed (docs/DECISIONS.md).

Transformer and block forwards are modified copies of diffusers' QwenImageTransformer2DModel / QwenImageTransformerBlock
forwards (no ControlNet, no gradient checkpointing, no text mask: `nomask` drops the all-true mask before this runs)
with the K/V plumbing added (Copyright 2025 Qwen-Image Team, The HuggingFace Team, Apache-2.0, see NOTICE). Requires engine/processor.py's fused processor. CFG branches (one transformer call each
per step) keep separate records.
"""

from __future__ import annotations

import types
from math import prod

import torch

from engine.state import CKV


def block_forward(self, hidden_states, encoder_hidden_states, temb, image_rotary_emb, modulate_index,
                  kc=None, vc=None, record_from: int = -1):
    img_mod_params = self.img_mod(temb)
    if self.zero_cond_t:
        temb = torch.chunk(temb, 2, dim=0)[0]
    txt_mod_params = self.txt_mod(temb)
    img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)
    txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)

    img_modulated, img_gate1 = self._modulate(self.img_norm1(hidden_states), img_mod1, modulate_index)
    txt_modulated, txt_gate1 = self._modulate(self.txt_norm1(encoder_hidden_states), txt_mod1)

    out = self.attn.processor(self.attn, hidden_states=img_modulated, encoder_hidden_states=txt_modulated,
                              encoder_hidden_states_mask=None, image_rotary_emb=image_rotary_emb,
                              ckv=None if kc is None else (kc, vc), record_from=record_from)
    img_attn_output, txt_attn_output = out[0], out[1]

    hidden_states = hidden_states + img_gate1 * img_attn_output
    encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_attn_output

    img_modulated2, img_gate2 = self._modulate(self.img_norm2(hidden_states), img_mod2, modulate_index)
    hidden_states = hidden_states + img_gate2 * self.img_mlp(img_modulated2)

    txt_modulated2, txt_gate2 = self._modulate(self.txt_norm2(encoder_hidden_states), txt_mod2)
    encoder_hidden_states = encoder_hidden_states + txt_gate2 * self.txt_mlp(txt_modulated2)

    if record_from >= 0:
        return encoder_hidden_states, hidden_states, out[2], out[3]
    return encoder_hidden_states, hidden_states


def _modulate_index(self, img_shapes, device):
    key = (repr(img_shapes), str(device))
    cache = self.__dict__.setdefault("_angles_mi", {})
    t = cache.get(key)
    if t is None:
        t = torch.tensor([[0] * prod(s[0]) + [1] * sum(prod(x) for x in s[1:]) for s in img_shapes],
                         device=device, dtype=torch.int)
        cache[key] = t
    return t


from diffusers.models.modeling_outputs import Transformer2DModelOutput  # noqa: E402


def transformer_forward(self, hidden_states, encoder_hidden_states=None, encoder_hidden_states_mask=None,
                        timestep=None, img_shapes=None, guidance=None, attention_kwargs=None,
                        controlnet_block_samples=None, additional_t_cond=None, return_dict=True):
    assert encoder_hidden_states_mask is None and controlnet_block_samples is None
    branch = CKV["calls"]
    CKV["calls"] += 1
    if branch > 0 and CKV["cfg_from"] and CKV["step"] >= CKV["cfg_from"] and branch in CKV["cfg_out"]:
        # late steps: the negative branch = this step's positive prediction minus the guidance difference
        # (positive - negative) of the last step where both were computed
        cond_now = CKV["cfg_out"]["cond_now"]
        out = cond_now - CKV["cfg_out"][("delta", branch)]
        return (out,) if not return_dict else Transformer2DModelOutput(sample=out)
    n = prod(img_shapes[0][0])                      # noisy-image tokens (first image of each sample)
    store = CKV["store"]
    reuse = CKV["from"] > 0 and CKV["step"] >= CKV["from"] and branch in store
    record = CKV["from"] > 0 and CKV["step"] < CKV["from"]
    src = branch
    if CKV["share"] and branch > 0 and 0 in store:
        # CFG: the negative-prompt branch attends to the positive branch's condition K/V of this step
        reuse, record, src = True, False, 0

    mi = _modulate_index(self, img_shapes, hidden_states.device) if self.zero_cond_t else None
    if reuse:
        hidden_states = hidden_states[:, :n]
        mi = mi[:, :n] if mi is not None else None
    hidden_states = self.img_in(hidden_states)
    timestep = timestep.to(hidden_states.dtype)
    if self.zero_cond_t:
        timestep = torch.cat([timestep, timestep * 0], dim=0)
    encoder_hidden_states = self.txt_in(self.txt_norm(encoder_hidden_states))
    s_txt = encoder_hidden_states.shape[1]
    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000
    temb = (self.time_text_embed(timestep, hidden_states, additional_t_cond) if guidance is None
            else self.time_text_embed(timestep, guidance, hidden_states, additional_t_cond))
    img_freqs, txt_freqs = self.pos_embed(img_shapes, max_txt_seq_len=s_txt, device=hidden_states.device)
    if reuse:
        img_freqs = img_freqs[:n]
    rope = (img_freqs, txt_freqs)

    if record:
        rec = store.setdefault(branch, [None] * len(self.transformer_blocks))
    cache = CKV["cache"]
    skip = False
    for i, block in enumerate(self.transformer_blocks):
        if skip:
            break
        if i == 1 and cache is not None:
            skip = _cache_check(cache, branch, h_in, e_in, hidden_states, encoder_hidden_states)
            if skip:
                ent = cache["store"][branch]
                hidden_states = hidden_states + _fit(ent["rh"], hidden_states)
                encoder_hidden_states = encoder_hidden_states + ent["re"]
                break
            h1, e1 = hidden_states, encoder_hidden_states
        if i == 0:
            h_in, e_in = hidden_states, encoder_hidden_states
        if reuse:
            kc, vc = store[src][i]
            encoder_hidden_states, hidden_states = block(hidden_states, encoder_hidden_states, temb, rope, mi,
                                                         kc, vc)
        elif record:
            encoder_hidden_states, hidden_states, kc, vc = block(hidden_states, encoder_hidden_states, temb, rope,
                                                                 mi, None, None, s_txt + n)
            rec[i] = (kc, vc)
        else:
            encoder_hidden_states, hidden_states = block(hidden_states, encoder_hidden_states, temb, rope, mi)

    if cache is not None and not skip:
        ent = cache["store"][branch]
        ent["rh"], ent["re"] = hidden_states - h1, encoder_hidden_states - e1
    if self.zero_cond_t:
        temb = temb.chunk(2, dim=0)[0]
    output = self.proj_out(self.norm_out(hidden_states, temb))
    if CKV["cfg_from"]:
        if branch == 0:
            CKV["cfg_out"]["cond_now"] = output
        else:
            CKV["cfg_out"][branch] = True
            CKV["cfg_out"][("delta", branch)] = CKV["cfg_out"]["cond_now"] - output
    if not return_dict:
        return (output,)
    return Transformer2DModelOutput(sample=output)


def _fit(t, like):
    """Previous-step tensors are full length before the first K/V-reuse step: keep the noisy-token prefix."""
    return t[:, :like.shape[1]] if t.shape[1] != like.shape[1] else t


def _cache_check(cache, branch, h_in, e_in, h1, e1) -> bool:
    """First-block residual cache (DBCache F1B0 semantics, as cache-dit's `dbc_v` preset): compute block 0; if its
    residual changed by less than `rdt` (relative mean absolute difference) since the last fully computed step, reuse
    that step's residual of blocks 1..59. Warm-up steps and a cap on consecutive cached steps as in cache-dit."""
    r1 = h1 - h_in
    ent = cache["store"].get(branch)
    hit = False
    if ent is not None and ent["r1"].shape[1] < r1.shape[1]:
        ent = None                                # previous step ran at a lower resolution (engine/loop.py)
    if ent is not None and CKV["step"] >= cache["warmup"] and ent["cont"] < cache["mcc"]:
        prev = _fit(ent["r1"], r1)
        diff = (r1 - prev).abs().mean() / prev.abs().mean().clamp_min(1e-12)
        hit = bool(diff < cache["rdt"])            # one host sync per step, as in cache-dit
    if hit:
        ent["cont"] += 1
        cache["hits"] += 1
        return True
    cache["store"][branch] = {"r1": r1, "cont": 0}
    return False


def install(transformer, from_step: int, cache: str = "", share: bool = False, cfg_from: int = 0):
    """Swap in the K/V-aware forwards (before torch.compile of the blocks and before the nomask wrapper)."""
    CKV["from"] = from_step
    CKV["share"] = share
    CKV["cfg_from"] = cfg_from
    if cache:
        rdt, warmup, mcc = cache.split(":")
        CKV["cache"] = {"rdt": float(rdt), "warmup": int(warmup), "mcc": int(mcc), "store": {}, "hits": 0}
    for blk in transformer.transformer_blocks:
        blk.forward = types.MethodType(block_forward, blk)
    transformer.forward = types.MethodType(transformer_forward, transformer)


def reset():
    CKV["step"] = 0
    CKV["calls"] = 0
    CKV["store"].clear()
    CKV["cfg_out"].clear()
    if CKV["cache"] is not None:
        CKV["cache"]["store"].clear()


def on_step_end(i: int):
    CKV["step"] = i + 1
    CKV["calls"] = 0
