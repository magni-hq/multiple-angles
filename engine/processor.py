"""Attention processor for QwenImageTransformerBlock with fused QKV projections and a pluggable attention kernel.

Same math as diffusers' QwenDoubleStreamAttnProcessor2_0 (QK RMS-norm, complex RoPE, joint [text, image]
attention, separate output projections); differences are only in how the work is launched:
  * img q/k/v -> one GEMM (N = 3 * 3072), txt q/k/v -> one GEMM: the shared input is quantized once.
  * attention: torch SDPA (cuDNN) on [B, H, S, D], or an alternative kernel set via ATTN_IMPL.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.transformers.transformer_qwenimage import apply_rotary_emb_qwen
from torch.nn.attention import SDPBackend, sdpa_kernel

from engine.state import PREC

ATTN_IMPL = {"name": "cudnn"}   # module-level switch: "cudnn", "flash", "sage2", "sage3"


ROPE = {"real": True}
LAYOUT = {"bhsd": True}
QKV_KERNEL = {"on": False}   # engine/kernels/joint_qkv.py: norm + RoPE + joint cat in one Triton pass


def rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Same math as diffusers' apply_rotary_emb_qwen(use_real=False) (adjacent channel pairs as complex numbers),
    written with real cos/sin so torch.compile fuses it (the complex view lowers to unfused aten kernels)."""
    if not ROPE["real"]:
        return apply_rotary_emb_qwen(x, freqs, use_real=False)
    xf = x.float()
    x0, x1 = xf[..., 0::2], xf[..., 1::2]
    c = freqs.real[None, :, None, :]
    s_ = freqs.imag[None, :, None, :]
    return torch.stack([x0 * c - x1 * s_, x0 * s_ + x1 * c], -1).flatten(-2).to(x.dtype)


def fuse_linears(lins: list[nn.Linear]) -> nn.Linear:
    out = sum(l.out_features for l in lins)
    f = nn.Linear(lins[0].in_features, out, bias=lins[0].bias is not None,
                  device=lins[0].weight.device, dtype=lins[0].weight.dtype)
    with torch.no_grad():
        f.weight.copy_(torch.cat([l.weight for l in lins], 0))
        if f.bias is not None:
            f.bias.copy_(torch.cat([l.bias for l in lins], 0))
    return f


def attention(q, k, v, mask):
    """q, k, v: [B, H, S, D] bf16. mask: None or [B, 1, 1, S] bool."""
    name = ATTN_IMPL["name"]
    if PREC["fp8"] and PREC["late_attn"]:
        name = PREC["late_attn"]
    if mask is None and name == "sage2":
        import sageattention
        return sageattention.sageattn(q, k, v, tensor_layout="HND", is_causal=False)
    if mask is None and name == "sage3":
        from sageattn3 import sageattn3_blackwell
        return sageattn3_blackwell(q, k, v, is_causal=False)
    be = {"cudnn": SDPBackend.CUDNN_ATTENTION, "flash": SDPBackend.FLASH_ATTENTION}.get(name, SDPBackend.CUDNN_ATTENTION)
    if mask is not None:
        be = SDPBackend.EFFICIENT_ATTENTION
    with sdpa_kernel(be):                  # exactly one backend: given a list, torch prefers mem-efficient over cuDNN
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class FusedQwenAttnProcessor:
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, encoder_hidden_states_mask=None,
                 attention_mask=None, image_rotary_emb=None, ckv=None, record_from: int = -1):
        """ckv: (K, V) [B, H, S_cond, D] appended to the keys/values (engine/ckv.py reuse); record_from >= 0: also
        return K[:, :, record_from:], V[:, :, record_from:] (the condition tokens' part of the joint sequence)."""
        b, s_img, _ = hidden_states.shape
        s_txt = encoder_hidden_states.shape[1]
        hd = attn.inner_dim // attn.heads
        h = attn.heads

        if QKV_KERNEL["on"] and image_rotary_emb is not None and encoder_hidden_states_mask is None:
            from engine.kernels.joint_qkv import joint_qkv
            img_freqs, txt_freqs = image_rotary_emb
            q, k, v = joint_qkv(attn.img_qkv(hidden_states), attn.txt_qkv(encoder_hidden_states),
                                attn.norm_q.weight, attn.norm_k.weight, attn.norm_added_q.weight,
                                attn.norm_added_k.weight, img_freqs, txt_freqs, h, attn.norm_q.eps)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            if ckv is not None:
                k, v = torch.cat([k, ckv[0]], 2), torch.cat([v, ckv[1]], 2)
            o = attention(q, k, v, None)
            o = o.transpose(1, 2).flatten(2, 3).to(q.dtype)
            txt_o, img_o = o[:, :s_txt], o[:, s_txt:]
            outs = (attn.to_out[0](img_o.contiguous()), attn.to_add_out(txt_o.contiguous()))
            if record_from >= 0:
                return outs + (k[:, :, record_from:].contiguous(), v[:, :, record_from:].contiguous())
            return outs
        img = attn.img_qkv(hidden_states).view(b, s_img, 3, h, hd)
        txt = attn.txt_qkv(encoder_hidden_states).view(b, s_txt, 3, h, hd)
        iq, ik, iv = img.unbind(2)
        tq, tk, tv = txt.unbind(2)
        iq, ik = attn.norm_q(iq), attn.norm_k(ik)
        tq, tk = attn.norm_added_q(tq), attn.norm_added_k(tk)
        if image_rotary_emb is not None:
            img_freqs, txt_freqs = image_rotary_emb
            iq, ik = rope(iq, img_freqs), rope(ik, img_freqs)
            tq, tk = rope(tq, txt_freqs), rope(tk, txt_freqs)
        q = torch.cat([tq, iq], 1).transpose(1, 2)
        k = torch.cat([tk, ik], 1).transpose(1, 2)
        v = torch.cat([tv, iv], 1).transpose(1, 2)
        if LAYOUT["bhsd"]:     # one fused norm+rope+cat+transpose write; cuDNN then needs no layout copies
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        if ckv is not None:
            k, v = torch.cat([k, ckv[0]], 2), torch.cat([v, ckv[1]], 2)
        mask = None
        if encoder_hidden_states_mask is not None:
            im = torch.ones((b, s_img), dtype=torch.bool, device=hidden_states.device)
            mask = torch.cat([encoder_hidden_states_mask, im], 1)[:, None, None, :]
        o = attention(q, k, v, mask).transpose(1, 2).flatten(2, 3).to(q.dtype)
        txt_o, img_o = o[:, :s_txt], o[:, s_txt:]
        outs = (attn.to_out[0](img_o.contiguous()), attn.to_add_out(txt_o.contiguous()))
        if record_from >= 0:
            return outs + (k[:, :, record_from:].contiguous(), v[:, :, record_from:].contiguous())
        return outs


def install(transformer):
    """Fuse q/k/v (img) and add_q/k/v (txt) of every block (BF16, before quantization) and swap the processor."""
    for blk in transformer.transformer_blocks:
        a = blk.attn
        a.img_qkv = fuse_linears([a.to_q, a.to_k, a.to_v])
        a.txt_qkv = fuse_linears([a.add_q_proj, a.add_k_proj, a.add_v_proj])
        del a.to_q, a.to_k, a.to_v, a.add_q_proj, a.add_k_proj, a.add_v_proj
        a.set_processor(FusedQwenAttnProcessor())
    torch.cuda.empty_cache()
