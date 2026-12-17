"""Per-step numerics state shared by engine/fast.py (linears) and engine/processor.py (attention).

fp8: the current denoising step runs the low-precision path (FP8 linears; `late_attn` attention if set).
torch.compile guards on these values, so each block keeps one graph per state.
"""

PREC = {"fp8": True, "late_attn": ""}
