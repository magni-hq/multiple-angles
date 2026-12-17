"""One Triton pass for the joint attention prologue of a QwenImage block:
  QKV GEMM outputs (img [B, S_img, 3*H*D], txt [B, S_txt, 3*H*D])
  -> RMSNorm(q), RMSNorm(k) with per-stream weights -> RoPE (adjacent channel pairs, per-stream freqs)
  -> joint [txt, img] q, k, v as [B, S_txt + S_img, H, D] (cuDNN SDPA takes the permuted [B, H, S, D] view).

Rounding matches diffusers: RMSNorm in fp32 rounded to bf16, RoPE in fp32 on the bf16 value, rounded to bf16.
Replaces ~5 kernels (norms, rope, 3 cats, layout copies; ~480 us/block at 8.4k tokens).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _joint_qkv_kernel(img_ptr, txt_ptr, q_ptr, k_ptr, v_ptr,
                      wq_i, wk_i, wq_t, wk_t, cos_i, sin_i, cos_t, sin_t,
                      S_IMG, S_TXT, H: tl.constexpr, D: tl.constexpr, eps,
                      BLOCK_S: tl.constexpr):
    pid_s = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    S = S_TXT + S_IMG
    s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    valid = s < S
    is_txt = s < S_TXT
    si = tl.where(is_txt, 0, s - S_TXT)          # row in img stream
    st = tl.where(is_txt, s, 0)                  # row in txt stream
    d = tl.arange(0, D)
    HD: tl.constexpr = H * D
    row_img = (b * S_IMG + si) * (3 * HD) + h * D
    row_txt = (b * S_TXT + st) * (3 * HD) + h * D
    m_img = valid & (~is_txt)
    m_txt = valid & is_txt
    off_i = row_img[:, None] + d[None, :]
    off_t = row_txt[:, None] + d[None, :]
    q = tl.load(img_ptr + off_i, mask=m_img[:, None], other=0.0).to(tl.float32) + \
        tl.load(txt_ptr + off_t, mask=m_txt[:, None], other=0.0).to(tl.float32)
    k = tl.load(img_ptr + off_i + HD, mask=m_img[:, None], other=0.0).to(tl.float32) + \
        tl.load(txt_ptr + off_t + HD, mask=m_txt[:, None], other=0.0).to(tl.float32)
    v = tl.load(img_ptr + off_i + 2 * HD, mask=m_img[:, None], other=0.0) + \
        tl.load(txt_ptr + off_t + 2 * HD, mask=m_txt[:, None], other=0.0)
    # RMSNorm (fp32), per-stream weights, round to bf16
    wq = tl.where(is_txt[:, None], tl.load(wq_t + d)[None, :].to(tl.float32), tl.load(wq_i + d)[None, :].to(tl.float32))
    wk = tl.where(is_txt[:, None], tl.load(wk_t + d)[None, :].to(tl.float32), tl.load(wk_i + d)[None, :].to(tl.float32))
    q = (q * tl.rsqrt(tl.sum(q * q, axis=1) / D + eps)[:, None]).to(tl.bfloat16).to(tl.float32)
    q = (q * wq).to(tl.bfloat16).to(tl.float32)
    k = (k * tl.rsqrt(tl.sum(k * k, axis=1) / D + eps)[:, None]).to(tl.bfloat16).to(tl.float32)
    k = (k * wk).to(tl.bfloat16).to(tl.float32)
    # RoPE on adjacent pairs
    p = tl.arange(0, D // 2)
    ci = (si[:, None] * (D // 2) + p[None, :])
    ct = (st[:, None] * (D // 2) + p[None, :])
    c = tl.where(is_txt[:, None], tl.load(cos_t + ct, mask=m_txt[:, None], other=0.0),
                 tl.load(cos_i + ci, mask=m_img[:, None], other=0.0))
    sn = tl.where(is_txt[:, None], tl.load(sin_t + ct, mask=m_txt[:, None], other=0.0),
                  tl.load(sin_i + ci, mask=m_img[:, None], other=0.0))
    q0, q1 = tl.split(tl.reshape(q, (BLOCK_S, D // 2, 2)))
    k0, k1 = tl.split(tl.reshape(k, (BLOCK_S, D // 2, 2)))
    qo = tl.reshape(tl.join(q0 * c - q1 * sn, q0 * sn + q1 * c), (BLOCK_S, D))
    ko = tl.reshape(tl.join(k0 * c - k1 * sn, k0 * sn + k1 * c), (BLOCK_S, D))
    out = ((b * S + s) * HD + h * D)[:, None] + d[None, :]
    tl.store(q_ptr + out, qo.to(tl.bfloat16), mask=valid[:, None])
    tl.store(k_ptr + out, ko.to(tl.bfloat16), mask=valid[:, None])
    tl.store(v_ptr + out, v.to(tl.bfloat16), mask=valid[:, None])


@torch.library.custom_op("angles::joint_qkv", mutates_args=())
def joint_qkv(img_qkv: torch.Tensor, txt_qkv: torch.Tensor, wq_i: torch.Tensor, wk_i: torch.Tensor,
              wq_t: torch.Tensor, wk_t: torch.Tensor, img_freqs: torch.Tensor, txt_freqs: torch.Tensor,
              heads: int, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, s_img, n3 = img_qkv.shape
    s_txt = txt_qkv.shape[1]
    d = n3 // 3 // heads
    s = s_img + s_txt
    q = torch.empty(b, s, heads, d, device=img_qkv.device, dtype=torch.bfloat16)
    k, v = torch.empty_like(q), torch.empty_like(q)
    fi = torch.view_as_real(img_freqs.to(torch.complex64)).float()
    ft = torch.view_as_real(txt_freqs.to(torch.complex64)).float()
    ci, sni = fi[..., 0].contiguous(), fi[..., 1].contiguous()
    ct, snt = ft[..., 0].contiguous(), ft[..., 1].contiguous()
    BLOCK_S = 32
    grid = (triton.cdiv(s, BLOCK_S), heads, b)
    _joint_qkv_kernel[grid](img_qkv.contiguous(), txt_qkv.contiguous(), q, k, v, wq_i, wk_i, wq_t, wk_t,
                            ci, sni, ct, snt, s_img, s_txt, heads, d, eps, BLOCK_S=BLOCK_S, num_warps=4)
    return q, k, v


@joint_qkv.register_fake
def _(img_qkv, txt_qkv, wq_i, wk_i, wq_t, wk_t, img_freqs, txt_freqs, heads, eps):
    b, s_img, n3 = img_qkv.shape
    d = n3 // 3 // heads
    s = s_img + txt_qkv.shape[1]
    q = img_qkv.new_empty(b, s, heads, d)
    return q, torch.empty_like(q), torch.empty_like(q)
