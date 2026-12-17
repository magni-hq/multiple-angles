"""NVFP4 (E2M1 values, E4M3 scale per 16 elements, swizzled 128x4 scale tiles) for torch._scaled_mm on sm_120.

* Weights: quantized offline with a per-tensor global scale so block scales use the E4M3 normal range.
* Activations: one Triton pass per linear (amax per 16-block -> scale -> round-to-nearest E2M1 -> pack 2/byte),
  writing scales directly in cuBLAS' blocked layout. Activations use no global scale (post-norm DiT activations
  keep block amax / 6 inside the E4M3 range); the weight global scale is undone on the output.

Scale layout (cuBLAS / torchao `to_blocked`): scales [R, C] (R rows, C = K/16), padded to R%128 == 0, C%4 == 0,
tiled 128x4 row-major over tiles; inside a tile element (r, c) sits at (r % 32) * 16 + (r // 32) * 4 + c.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

E2M1_MAX = 6.0
E4M3_MAX = 448.0
FP4 = torch.float4_e2m1fn_x2
E2M1_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _ceil(a, b):
    return (a + b - 1) // b


def swizzle_offsets(r: torch.Tensor, c: torch.Tensor, n_col_tiles: int) -> torch.Tensor:
    tile = (r // 128) * n_col_tiles + c // 4
    return tile * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + (c % 4)


def _e2m1_codes(y: torch.Tensor) -> torch.Tensor:
    """Round |y| <= 6 to nearest E2M1 (ties away from zero at the midpoints, as the Triton kernel), return 4-bit codes."""
    a = y.abs()
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=y.device)
    code = torch.bucketize(a, mids, right=True)  # 0..7
    return code.to(torch.uint8) | ((y < 0).to(torch.uint8) << 3)


def quantize_ref(x: torch.Tensor, global_scale: float = 1.0):
    """Reference (PyTorch) NVFP4 quantization of a [R, K] matrix. Returns packed [Rp, K/2], swizzled scales, Rp."""
    r, k = x.shape
    assert k % 64 == 0
    rp = _ceil(r, 128) * 128
    xf = torch.zeros(rp, k, device=x.device, dtype=torch.float32)
    xf[:r] = x.float() * global_scale
    blk = xf.view(rp, k // 16, 16)
    s = (blk.abs().amax(-1) / E2M1_MAX).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    sf = s.float()
    y = torch.where(sf[..., None] > 0, blk / sf[..., None].clamp(min=1e-30), torch.zeros_like(blk)).clamp(-6, 6)
    codes = _e2m1_codes(y).view(rp, k)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    c = k // 16
    rr, cc = torch.meshgrid(torch.arange(rp, device=x.device), torch.arange(c, device=x.device), indexing="ij")
    out_s = torch.zeros(rp * c, dtype=torch.uint8, device=x.device)      # index via uint8 (fp8 indexing is GPU-only)
    out_s[swizzle_offsets(rr.flatten(), cc.flatten(), c // 4)] = s.flatten().view(torch.uint8)
    return packed.view(FP4), out_s.view(torch.float8_e4m3fn), rp


def dequantize_ref(packed: torch.Tensor, scales: torch.Tensor, rp: int, k: int, global_scale: float = 1.0):
    p = packed.view(torch.uint8)
    lo, hi = p & 0xF, p >> 4
    codes = torch.stack([lo, hi], -1).view(rp, k)
    vals = E2M1_VALUES.to(p.device)[(codes & 7).long()] * torch.where((codes & 8) > 0, -1.0, 1.0)
    c = k // 16
    rr, cc = torch.meshgrid(torch.arange(rp, device=p.device), torch.arange(c, device=p.device), indexing="ij")
    s = scales.view(torch.uint8)[swizzle_offsets(rr.flatten(), cc.flatten(), c // 4)].view(torch.float8_e4m3fn)
    s = s.float().view(rp, c)
    return (vals.view(rp, c, 16) * s[..., None]).view(rp, k) / global_scale


@triton.jit
def _act_quant_kernel(x_ptr, q_ptr, s_ptr, g_ptr, M, K, stride_xm, n_col_tiles,
                      GROUPS: tl.constexpr):
    # one program: one row, GROUPS consecutive 16-element blocks
    m = tl.program_id(0)
    gb = tl.program_id(1) * GROUPS
    g = gb + tl.arange(0, GROUPS)
    e = tl.arange(0, 16)
    col = g[:, None] * 16 + e[None, :]
    valid_row = m < M
    x = tl.load(x_ptr + m * stride_xm + col, mask=(col < K) & valid_row, other=0.0).to(tl.float32)
    x = x * tl.load(g_ptr + m)          # per-row global scale: row amax -> 6 * 448
    amax = tl.max(tl.abs(x), axis=1)
    s = tl.minimum(amax / 6.0, 448.0)
    s8 = s.to(tl.float8e4nv)
    sf = s8.to(tl.float32)
    y = tl.where(sf[:, None] > 0, x / tl.maximum(sf[:, None], 1e-30), 0.0)
    a = tl.minimum(tl.abs(y), 6.0)
    code = ((a >= 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a >= 1.25).to(tl.int32) + (a >= 1.75).to(tl.int32)
            + (a >= 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32) + (a >= 5.0).to(tl.int32))
    code = code | ((y < 0).to(tl.int32) << 3)
    pair = tl.reshape(code, (GROUPS, 8, 2))
    lo, hi = tl.split(pair)
    byte = (lo | (hi << 4)).to(tl.uint8)
    bcol = g[:, None] * 8 + tl.arange(0, 8)[None, :]
    tl.store(q_ptr + m * (K // 2) + bcol, byte, mask=bcol < K // 2)
    tile = (m // 128) * n_col_tiles + g // 4
    off = tile * 512 + (m % 32) * 16 + ((m % 128) // 32) * 4 + (g % 4)
    tl.store(s_ptr + off, s8, mask=g < K // 16)


def quantize_act(x: torch.Tensor, g: torch.Tensor | None = None):
    """x [M, K] bf16 (K % 64 == 0) -> (packed [Mp, K/2] fp4x2, swizzled scales, Mp). Rows >= M are zero.
    g: per-row fp32 multiplier [Mp] applied before quantization (default: ones)."""
    m, k = x.shape
    mp = _ceil(m, 128) * 128
    if g is None:
        g = torch.ones(mp, device=x.device, dtype=torch.float32)
    q = torch.empty(mp, k // 2, device=x.device, dtype=torch.uint8)
    s = torch.empty(mp * (k // 16), device=x.device, dtype=torch.float8_e4m3fn)
    groups = 32
    grid = (mp, _ceil(k // 16, groups))
    _act_quant_kernel[grid](x, q, s, g, m, k, x.stride(0), k // 64, GROUPS=groups)
    return q.view(FP4), s, mp


@triton.jit
def _act_quant_rowscale_kernel(x_ptr, q_ptr, s_ptr, ginv_ptr, M, K, stride_xm, n_col_tiles,
                               GROUPS: tl.constexpr):
    """One program per row: pass 1 row amax -> per-row scale g (row amax -> 6*448); pass 2 quantize x*g.
    Writes 1/g for the output rescale (done in the compiled graph, fused with bias / consumers)."""
    m = tl.program_id(0)
    e = tl.arange(0, 16)
    valid_row = m < M
    amax = tl.zeros((GROUPS,), dtype=tl.float32)
    for gb in range(0, tl.cdiv(K // 16, GROUPS)):
        g = gb * GROUPS + tl.arange(0, GROUPS)
        col = g[:, None] * 16 + e[None, :]
        x = tl.load(x_ptr + m * stride_xm + col, mask=(col < K) & valid_row, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=1))
    ra = tl.maximum(tl.max(amax, axis=0), 1e-12)
    gs = 2688.0 / ra
    tl.store(ginv_ptr + m, ra / 2688.0)
    for gb in range(0, tl.cdiv(K // 16, GROUPS)):
        g = gb * GROUPS + tl.arange(0, GROUPS)
        col = g[:, None] * 16 + e[None, :]
        x = tl.load(x_ptr + m * stride_xm + col, mask=(col < K) & valid_row, other=0.0).to(tl.float32) * gs
        bmax = tl.max(tl.abs(x), axis=1)
        s8 = tl.minimum(bmax / 6.0, 448.0).to(tl.float8e4nv)
        sf = s8.to(tl.float32)
        y = tl.where(sf[:, None] > 0, x / tl.maximum(sf[:, None], 1e-30), 0.0)
        a = tl.minimum(tl.abs(y), 6.0)
        code = ((a >= 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a >= 1.25).to(tl.int32)
                + (a >= 1.75).to(tl.int32) + (a >= 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32)
                + (a >= 5.0).to(tl.int32))
        code = code | ((y < 0).to(tl.int32) << 3)
        lo, hi = tl.split(tl.reshape(code, (GROUPS, 8, 2)))
        byte = (lo | (hi << 4)).to(tl.uint8)
        bcol = g[:, None] * 8 + tl.arange(0, 8)[None, :]
        tl.store(q_ptr + m * (K // 2) + bcol, byte, mask=bcol < K // 2)
        tile = (m // 128) * n_col_tiles + g // 4
        off = tile * 512 + (m % 32) * 16 + ((m % 128) // 32) * 4 + (g % 4)
        tl.store(s_ptr + off, s8, mask=g < K // 16)


@torch.library.custom_op("angles::nvfp4_mm", mutates_args=())
def nvfp4_mm(x2: torch.Tensor, w4: torch.Tensor, ws: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x2 [M, K] bf16 -> per-row-scaled NVFP4 quant -> GEMM with packed weight w4 [N, K/2] (uint8).
    Returns (y [M, N] bf16 in the row-scaled domain, 1/g [M, 1] fp32); caller computes y * (1/g) / gw + bias."""
    m, k = x2.shape
    mp = _ceil(m, 128) * 128
    q = torch.empty(mp, k // 2, device=x2.device, dtype=torch.uint8)
    s = torch.empty(mp * (k // 16), device=x2.device, dtype=torch.float8_e4m3fn)
    ginv = torch.empty(mp, device=x2.device, dtype=torch.float32)
    _act_quant_rowscale_kernel[(mp,)](x2, q, s, ginv, m, k, x2.stride(0), k // 64, GROUPS=64)
    y = torch._scaled_mm(q.view(FP4), w4.view(FP4).t(), scale_a=s, scale_b=ws, out_dtype=torch.bfloat16)
    return (y[:m].contiguous() if mp != m else y), ginv[:m, None].contiguous()


@nvfp4_mm.register_fake
def _(x2, w4, ws):
    return (x2.new_empty((x2.shape[0], w4.shape[0]), dtype=torch.bfloat16),
            x2.new_empty((x2.shape[0], 1), dtype=torch.float32))


class NVFP4Linear(torch.nn.Module):
    def __init__(self, lin: torch.nn.Linear):
        super().__init__()
        w = lin.weight.detach()
        self.out_features, self.in_features = w.shape
        amax = w.float().abs().max().item()
        self.gw = E4M3_MAX * E2M1_MAX / max(amax, 1e-12)
        q, s, _ = quantize_ref(w, self.gw)
        self.register_buffer("w4", q.view(torch.uint8))
        self.register_buffer("ws", s)
        self.bias = None if lin.bias is None else torch.nn.Parameter(lin.bias.detach().bfloat16(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        x2 = x.reshape(-1, shp[-1]).contiguous()
        y, ginv = nvfp4_mm(x2, self.w4, self.ws)
        y = (y.float() * (ginv * (1.0 / self.gw))).to(torch.bfloat16)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*shp[:-1], self.out_features)
