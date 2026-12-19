"""Per-step numerics state shared by engine/fast.py (linears) and engine/processor.py (attention).

fp8: the current denoising step runs the low-precision path (FP8 linears; `late_attn` attention if set).
torch.compile guards on these values, so each block keeps one graph per state.
"""

PREC = {"fp8": True, "late_attn": "", "guide": False}

# engine/ckv.py: condition-image K/V reuse. from: first step that reuses (0 = off); step: current denoising step;
# calls: transformer calls so far in this step (CFG branch index); store: branch -> per-block (K, V).
# cache: engine/ckv.py's own first-block residual step cache (None = off).
# share: CFG branches > 0 reuse branch 0's condition K/V of the same step.
CKV = {"from": 0, "step": 0, "calls": 0, "store": {}, "cache": None, "share": False,
       # cfg_from: from this step on, CFG branches > 0 return their last computed prediction (cfg_out)
       "cfg_from": 0, "cfg_out": {}}
