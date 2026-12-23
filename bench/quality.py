"""Quality gate (D-003): compare a candidate output dir against the reference output dir, file by file.

Same subject, pose and seed in both dirs (names `<subject>_<k>.png`). Metrics per pair: LPIPS (alex),
PSNR, and DINOv2 CLS cosine similarity. Run inside a GPU container (modal_apps/baseline.py::gate).
"""

from __future__ import annotations

import math
import os

# Calibrated on the std set (24 images) against the noise floor: the *same* BF16 math through a different attention
# kernel scores LPIPS mean 0.029 (median 0.006, 3/24 images > 0.1: some seeds bifurcate), DINO 0.992
# (results/20261217-054028_fast_fal_RTXPRO6000_std_bf16cudnn.json). Gate = within ~2x of that floor.
# Decisions are taken on the std set only; 6-image smoke sets are too noisy for the mean.
GATE = {"lpips_mean_max": 0.06, "dino_cos_mean_min": 0.985}


def compare(ref_dir: str, cand_dir: str) -> dict:
    import lpips
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    dev = "cuda"
    lp = lpips.LPIPS(net="alex").to(dev)
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    dino = AutoModel.from_pretrained("facebook/dinov2-base").to(dev).eval()

    def t(img):
        a = torch.from_numpy(np.asarray(img, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
        return a.to(dev)

    @torch.no_grad()
    def emb(img):
        x = proc(images=img, return_tensors="pt").to(dev)
        return torch.nn.functional.normalize(dino(**x).last_hidden_state[:, 0], dim=-1)

    rows = []
    names = sorted(f for f in os.listdir(cand_dir) if f.endswith(".png"))
    for f in names:
        rp = os.path.join(ref_dir, f)
        if not os.path.exists(rp):
            continue
        a, b = Image.open(rp).convert("RGB"), Image.open(os.path.join(cand_dir, f)).convert("RGB")
        if a.size != b.size:
            b = b.resize(a.size)
        with torch.no_grad():
            l = float(lp(t(a), t(b)))
        mse = float(((np.asarray(a, np.float32) - np.asarray(b, np.float32)) ** 2).mean())
        psnr = 10 * math.log10(255 ** 2 / mse) if mse > 0 else float("inf")
        cos = float((emb(a) * emb(b)).sum())
        rows.append({"file": f, "lpips": round(l, 4), "psnr": round(psnr, 2), "dino_cos": round(cos, 4)})
    n = len(rows)
    summ = {"n": n}
    if n:
        summ["lpips_mean"] = round(sum(r["lpips"] for r in rows) / n, 4)
        summ["lpips_median"] = sorted(r["lpips"] for r in rows)[n // 2]
        summ["psnr_mean"] = round(sum(r["psnr"] for r in rows if r["psnr"] != float("inf")) / n, 2)
        summ["dino_cos_mean"] = round(sum(r["dino_cos"] for r in rows) / n, 4)
        summ["pass"] = summ["lpips_mean"] <= GATE["lpips_mean_max"] and summ["dino_cos_mean"] >= GATE["dino_cos_mean_min"]
    return {"summary": summ, "gate": GATE, "rows": rows}
