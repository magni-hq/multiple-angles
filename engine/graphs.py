"""Whole-transformer CUDA graphs: one graph per (input shapes, non-tensor args, precision state).

The transformer blocks are compiled per block (in place, so cache-dit hooks keep working), which leaves the Python
dispatch of 60 compiled blocks plus the glue between them on the CPU critical path of every forward. Capturing the
whole forward as a CUDA graph replays all of its kernels in one launch. Only for modes without step caching: the
cache's per-step decision is data-dependent Python control flow.

Graphs share one memory pool. Replays are sequential on one stream and each graph's outputs stay referenced by its
entry, so a later capture never reuses memory a live output occupies.
"""

from __future__ import annotations

import torch

from engine.state import PREC


class GraphedForward:
    def __init__(self, fwd, warmup: int = 2):
        self.fwd = fwd
        self.warmup = warmup
        self.entries: dict = {}
        self.pool = None
        self.failed: set = set()
        self.stats = {"captures": 0, "replays": 0, "eager": 0}
        self.enabled = True

    @staticmethod
    def _key(kw: dict) -> tuple:
        parts = [("fp8", PREC["fp8"]), ("late", PREC["late_attn"])]
        for k in sorted(kw):
            v = kw[k]
            if isinstance(v, torch.Tensor):
                parts.append((k, tuple(v.shape), v.dtype, v.device.type))
            else:
                parts.append((k, repr(v)))
        return tuple(parts)

    def __call__(self, *args, **kw):
        if args or not self.enabled or torch.is_grad_enabled():
            self.stats["eager"] += 1
            return self.fwd(*args, **kw)
        key = self._key(kw)
        ent = self.entries.get(key)
        if ent is None:
            if key in self.failed:
                self.stats["eager"] += 1
                return self.fwd(**kw)
            ent = self._capture(key, kw)
            if ent is None:
                self.stats["eager"] += 1
                return self.fwd(**kw)
        g, static_in, out = ent
        for k, t in static_in.items():
            t.copy_(kw[k], non_blocking=True)
        g.replay()
        self.stats["replays"] += 1
        return _clone(out)

    def _capture(self, key, kw):
        static_in = {k: v.clone() for k, v in kw.items() if isinstance(v, torch.Tensor)}
        call_kw = dict(kw)
        call_kw.update(static_in)
        cur = torch.cuda.current_stream()
        s = torch.cuda.Stream()
        s.wait_stream(cur)
        try:
            with torch.cuda.stream(s):
                for _ in range(self.warmup):      # compile / autotune / fill caches outside the capture
                    self.fwd(**call_kw)
            cur.wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                out = self.fwd(**call_kw)
        except Exception as e:  # noqa: BLE001  (fall back to eager for this key, keep serving)
            print(f"[graphs] capture failed, eager for this key: {type(e).__name__}: {str(e)[:300]}", flush=True)
            self.failed.add(key)
            torch.cuda.synchronize()
            return None
        if self.pool is None:
            self.pool = g.pool()
        self.entries[key] = (g, static_in, out)
        self.stats["captures"] += 1
        return self.entries[key]


def _clone(o):
    if isinstance(o, torch.Tensor):
        return o.clone()
    if isinstance(o, tuple):
        return tuple(_clone(x) for x in o)
    if isinstance(o, list):
        return [_clone(x) for x in o]
    if isinstance(o, dict):
        return type(o)({k: _clone(v) for k, v in o.items()})
    if hasattr(o, "to_tuple"):          # diffusers output dataclass
        return type(o)(*(_clone(x) for x in o.to_tuple()))
    return o


def _patch_modulate_index(transformer):
    """diffusers builds the zero_cond_t `modulate_index` from a Python list on every forward (a pageable host-to-device
    copy, illegal inside a graph capture). Cache it per `img_shapes`: wrap the forward so `torch.tensor` inside the
    transformer module returns the cached device tensor for that call."""
    import types
    from diffusers.models.transformers import transformer_qwenimage as tq
    cache: dict = {}
    real_torch = tq.torch

    class _TorchShim(types.ModuleType):
        def __getattr__(self, name):
            return getattr(real_torch, name)

    shim = _TorchShim("torch_shim")
    state = {"key": None}

    def tensor(data, *a, **k):
        key = state["key"]
        if key is not None and k.get("dtype") is real_torch.int and isinstance(data, list):
            t = cache.get((key, str(k.get("device"))))
            if t is None:
                t = real_torch.tensor(data, *a, **k)
                cache[(key, str(k.get("device")))] = t
            return t
        return real_torch.tensor(data, *a, **k)
    shim.tensor = tensor
    tq.torch = shim
    orig = transformer.forward

    def fwd(*a, **kw):
        shapes = kw.get("img_shapes")
        state["key"] = repr(shapes) if shapes is not None else None
        try:
            return orig(*a, **kw)
        finally:
            state["key"] = None
    transformer.forward = fwd


def install(transformer) -> GraphedForward:
    _patch_modulate_index(transformer)
    gf = GraphedForward(transformer.forward)
    transformer.forward = gf
    transformer._angles_graphs = gf
    return gf
