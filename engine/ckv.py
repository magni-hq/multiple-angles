"""Condition-image K/V reuse across denoising steps.

Qwen-Image-Edit runs the condition image's latent tokens (as many as the output's: ~4.1k of ~8.4k joint tokens at
1 MP) through every block at every step. With `zero_cond_t` they are modulated with t = 0 (a clean image) and change
only through joint attention to the noisy tokens. This records each block's condition K/V (after QK-norm + RoPE) in
the early, full-sequence steps and, from step `from_step` on, runs only the noisy image + text tokens through the
blocks, attending to the recorded condition K/V. Linears, norms and attention queries then cover roughly half the
tokens. An approximation: quality is measured, not assumed (docs/DECISIONS.md).

Transformer and block forwards are copies of diffusers' QwenImageTransformer2DModel / QwenImageTransformerBlock
forwards (no ControlNet, no gradient checkpointing, no text mask: `nomask` drops the all-true mask before this runs)
with the K/V plumbing added. Requires engine/processor.py's fused processor. CFG branches (one transformer call each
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


def transformer_forward(self, hidden_states, encoder_hidden_states=None, encoder_hidden_states_mask=None,
                        timestep=None, img_shapes=None, guidance=None, attention_kwargs=None,
                        controlnet_block_samples=None, additional_t_cond=None, return_dict=True):
    from diffusers.models.modeling_outputs import Transformer2DModelOutput
    assert encoder_hidden_states_mask is None and controlnet_block_samples is None
    branch = CKV["calls"]
    CKV["calls"] += 1
    n = prod(img_shapes[0][0])                      # noisy-image tokens (first image of each sample)
    store = CKV["store"]
    reuse = CKV["from"] > 0 and CKV["step"] >= CKV["from"] and branch in store
    record = CKV["from"] > 0 and CKV["step"] < CKV["from"]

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
    for i, block in enumerate(self.transformer_blocks):
        if reuse:
            kc, vc = store[branch][i]
            encoder_hidden_states, hidden_states = block(hidden_states, encoder_hidden_states, temb, rope, mi,
                                                         kc, vc)
        elif record:
            encoder_hidden_states, hidden_states, kc, vc = block(hidden_states, encoder_hidden_states, temb, rope,
                                                                 mi, None, None, s_txt + n)
            rec[i] = (kc, vc)
        else:
            encoder_hidden_states, hidden_states = block(hidden_states, encoder_hidden_states, temb, rope, mi)

    if self.zero_cond_t:
        temb = temb.chunk(2, dim=0)[0]
    output = self.proj_out(self.norm_out(hidden_states, temb))
    if not return_dict:
        return (output,)
    return Transformer2DModelOutput(sample=output)


def install(transformer, from_step: int):
    """Swap in the K/V-aware forwards (before torch.compile of the blocks and before the nomask wrapper)."""
    CKV["from"] = from_step
    for blk in transformer.transformer_blocks:
        blk.forward = types.MethodType(block_forward, blk)
    transformer.forward = types.MethodType(transformer_forward, transformer)


def reset():
    CKV["step"] = 0
    CKV["calls"] = 0
    CKV["store"].clear()


def on_step_end(i: int):
    CKV["step"] = i + 1
    CKV["calls"] = 0
