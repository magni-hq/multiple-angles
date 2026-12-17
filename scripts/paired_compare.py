"""Paired comparison of two systems on the same images (same subject/pose/seed, same reference):
per-image LPIPS and pose-judge P(same) differences, with 95 % bootstrap confidence intervals of the mean difference.

  python scripts/paired_compare.py <out_dir_a> <out_dir_b> [--ref fal_x72]

Reads per-image rows from results/ (run JSON `quality.rows`, `*_gate_<dir>_vs_<ref>.json`, and `*_judge_<ref>.json`).
"""

from __future__ import annotations

import argparse
import glob
import json
import random
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"


def lpips_rows(out_dir: str, ref: str) -> dict:
    best = {}
    for f in sorted(RES.glob(f"*_gate_{out_dir}_vs_{ref}.json")):
        best = {r["file"]: r["lpips"] for r in json.load(open(f))["rows"]}
    if best:
        return best
    for f in sorted(RES.glob("*.json")):
        try:
            r = json.load(open(f))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(r, dict) and str(r.get("out_dir", "")).endswith("/" + out_dir) and r.get("quality"):
            best = {x["file"]: x["lpips"] for x in r["quality"]["rows"]}
    return best


def judge_rows(out_dir: str, ref: str) -> dict:
    best = {}
    for f in sorted(RES.glob(f"*_judge_{ref}.json")):
        res = json.load(open(f)).get("results", {})
        if out_dir in res:
            best = {x["file"]: x["p_same"] for x in res[out_dir]["rows"]}
    return best


def boot(diffs: list[float], n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    rng = random.Random(seed)
    m = sum(diffs) / len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return m, means[int(0.025 * n)], means[int(0.975 * n)]


def compare(a: str, b: str, ref: str) -> dict:
    out = {"a": a, "b": b, "ref": ref}
    for name, fn in (("lpips", lpips_rows), ("p_same", judge_rows)):
        ra, rb = fn(a, ref), fn(b, ref)
        common = sorted(set(ra) & set(rb))
        if not common:
            out[name] = None
            continue
        m, lo, hi = boot([ra[k] - rb[k] for k in common])
        out[name] = {"n": len(common), "mean_a": round(sum(ra[k] for k in common) / len(common), 4),
                     "mean_b": round(sum(rb[k] for k in common) / len(common), 4),
                     "diff_a_minus_b": round(m, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--ref", default="fal_x72")
    args = ap.parse_args()
    print(json.dumps(compare(args.a, args.b, args.ref), indent=1))
