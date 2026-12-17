"""CPU tests of the PyTorch reference halves of engine/kernels (the GPU Triton kernels are checked bit-exactly against
these references on the RTX PRO 6000 by modal_apps/nvfp4_test.py and mxfp8_test.py). Triton is stubbed for import."""

import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if "triton" not in sys.modules:                      # import-only stub: the @triton.jit kernels are never launched here
    tri = types.ModuleType("triton")
    tri.jit = lambda f=None, **k: f if f is not None else (lambda g: g)
    tri.cdiv = lambda a, b: (a + b - 1) // b
    tl = types.ModuleType("triton.language")
    tl.constexpr = object
    tri.language = tl
    sys.modules["triton"], sys.modules["triton.language"] = tri, tl

from engine.kernels import mxfp8, nvfp4  # noqa: E402


def test_swizzle_is_a_bijection():
    rp, c = 256, 8
    rr, cc = torch.meshgrid(torch.arange(rp), torch.arange(c), indexing="ij")
    off = nvfp4.swizzle_offsets(rr.flatten(), cc.flatten(), c // 4)
    assert sorted(off.tolist()) == list(range(rp * c))
    # tile layout: (r % 32) * 16 + (r // 32 % 4) * 4 + c within a 128x4 tile
    assert nvfp4.swizzle_offsets(torch.tensor(33), torch.tensor(2), 2).item() == 1 * 16 + 1 * 4 + 2


def test_e2m1_codes_exact_values():
    vals = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -6.0])
    codes = nvfp4._e2m1_codes(vals)
    assert codes.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 9, 15]


def test_nvfp4_roundtrip_error():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(130, 128, generator=g)
    q, s, rp = nvfp4.quantize_ref(x)
    y = nvfp4.dequantize_ref(q, s, rp, 128)[:130]
    rel = ((y - x).norm() / x.norm()).item()
    assert rp == 256 and 0.05 < rel < 0.15          # ~E2M1 precision with E4M3 block scales


def test_nvfp4_global_scale_roundtrip():
    g = torch.Generator().manual_seed(1)
    w = torch.randn(128, 64, generator=g) * 0.01    # weight-like magnitudes need the global scale
    gw = 448 * 6 / w.abs().max().item()
    q, s, rp = nvfp4.quantize_ref(w, gw)
    y = nvfp4.dequantize_ref(q, s, rp, 64, gw)[:128]
    assert ((y - w).norm() / w.norm()).item() < 0.15


def test_mxfp8_roundtrip_error():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(128, 256, generator=g) * 3
    q, s, rp = mxfp8.quantize_ref(x)
    y = mxfp8.dequantize_ref(q, s, rp, 256)[:128]
    assert ((y - x).norm() / x.norm()).item() < 0.06
