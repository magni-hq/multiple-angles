"""MXFP8 (E4M3 values, E8M0 power-of-two scale per 32 elements along K, swizzled 128x4 scale tiles) for
torch._scaled_mm on sm_120. Finer-grained than per-token FP8 (outlier channels only hurt their own 32-block),
same tensor-core rate.

Scale choice (OCP MX spec): s = 2^(floor(log2(amax)) - 8), so amax / s lies in [256, 512) and values are
clamped to +-448 (the spec's saturating conversion); the per-block exponent never under/overflows E8M0.
Scale layout: as engine/kernels/nvfp4.py (tile 128 rows x 4 scale columns), with C = K / 32.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from engine.kernels.nvfp4 import _ceil, swizzle_offsets

FP8 = torch.float8_e4m3fn
E8M0 = torch.float8_e8m0fnu


def _block_scale_exp(amax: torch.Tensor) -> torch.Tensor:
    """integer exponent e with 2^e the block scale (amax > 0), as int32."""
    e = torch.floor(torch.log2(amax.clamp(min=2.0 ** -126))) - 8
    return e.clamp(-127, 127).to(torch.int32)


def quantize_ref(x: torch.Tensor):
    r, k = x.shape
    assert k % 128 == 0
    rp = _ceil(r, 128) * 128
    xf = torch.zeros(rp, k, device=x.device, dtype=torch.float32)
    xf[:r] = x.float()
    blk = xf.view(rp, k // 32, 32)
    e = _block_scale_exp(blk.abs().amax(-1))
    sc = torch.exp2(e.float())
    q = (blk / sc[..., None]).clamp(-448, 448).to(FP8).view(rp, k)
    c = k // 32
    rr, cc = torch.meshgrid(torch.arange(rp, device=x.device), torch.arange(c, device=x.device), indexing="ij")
    s = torch.empty(rp * c, dtype=torch.uint8, device=x.device)
    s[swizzle_offsets(rr.flatten(), cc.flatten(), c // 4)] = (e + 127).to(torch.uint8).flatten()
    return q, s.view(E8M0), rp


def dequantize_ref(q: torch.Tensor, s: torch.Tensor, rp: int, k: int):
    c = k // 32
    rr, cc = torch.meshgrid(torch.arange(rp, device=q.device), torch.arange(c, device=q.device), indexing="ij")
    e = s.view(torch.uint8)[swizzle_offsets(rr.flatten(), cc.flatten(), c // 4)].view(rp, c).float() - 127
    return (q.float().view(rp, c, 32) * torch.exp2(e)[..., None]).view(rp, k)


@triton.jit
def _act_quant_kernel(x_ptr, q_ptr, s_ptr, M, K, stride_xm, n_col_tiles, GROUPS: tl.constexpr):
    m = tl.program_id(0)
    g = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
    col = g[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(x_ptr + m * stride_xm + col, mask=(col < K) & (m < M), other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1.1754943508222875e-38)
    e = tl.floor(tl.log2(amax)) - 8.0
    e = tl.minimum(tl.maximum(e, -127.0), 127.0)
    y = x / tl.exp2(e)[:, None]
    y = tl.minimum(tl.maximum(y, -448.0), 448.0)
    tl.store(q_ptr + m * K + col, y.to(tl.float8e4nv), mask=col < K)
    tile = (m // 128) * n_col_tiles + g // 4
    off = tile * 512 + (m % 32) * 16 + ((m % 128) // 32) * 4 + (g % 4)
    tl.store(s_ptr + off, (e + 127.0).to(tl.uint8), mask=g < K // 32)


def quantize_act(x: torch.Tensor):
    m, k = x.shape
    mp = _ceil(m, 128) * 128
    q = torch.empty(mp, k, device=x.device, dtype=FP8)
    s = torch.empty(mp * (k // 32), device=x.device, dtype=torch.uint8)
    groups = 16
    _act_quant_kernel[(mp, _ceil(k // 32, groups))](x, q, s, m, k, x.stride(0), k // 128, GROUPS=groups)
    return q, s.view(E8M0), mp


@torch.library.custom_op("angles::mxfp8_mm", mutates_args=())
def mxfp8_mm(x2: torch.Tensor, w8: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    q, s, _ = quantize_act(x2)
    y = torch._scaled_mm(q, w8.t(), scale_a=s, scale_b=ws, out_dtype=torch.bfloat16)
    return y[: x2.shape[0]] if y.shape[0] != x2.shape[0] else y


@mxfp8_mm.register_fake
def _(x2, w8, ws):
    return x2.new_empty((x2.shape[0], w8.shape[0]), dtype=torch.bfloat16)


class MXFP8Linear(torch.nn.Module):
    def __init__(self, lin: torch.nn.Linear):
        super().__init__()
        w = lin.weight.detach()
        self.out_features, self.in_features = w.shape
        q, s, _ = quantize_ref(w)
        self.register_buffer("w8", q[: self.out_features].contiguous())
        self.register_buffer("ws", s)
        self.bias = None if lin.bias is None else torch.nn.Parameter(lin.bias.detach().bfloat16(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        y = mxfp8_mm(x.reshape(-1, shp[-1]).contiguous(), self.w8, self.ws)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*shp[:-1], self.out_features)
