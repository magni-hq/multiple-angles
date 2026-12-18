"""Speed vs quality frontier (72-image set, RTX PRO 6000) -> docs/frontier.png.

Numbers are copied from results/*.json (paths in docs/COMPETITORS.md / CHANGELOG.md). Lower-left is better.
x: median seconds per image; y: LPIPS mean vs the stock BF16 output of the same preset (lower = closer).

  python scripts/plot_frontier.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OURS, COMP = "#257de0", "#f47230"            # validated categorical slots 1-2 (dataviz default palette)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

# (label, seconds, lpips_mean, pose_agreement, ours?)
FAL = [
    ("diffusers stock", 36.71, 0.0, None, False),
    ("vLLM-Omni exact", 28.69, 0.039, 97.2, False),
    ("cache-dit", 17.66, 0.045, 93.1, False),
    ("vLLM-Omni + cache-dit", 11.85, 0.062, 97.2, False),
    ("SGLang + cache-dit", 11.98, 0.107, 86.1, False),
    ("exact", 27.70, 0.036, 97.2, True),
    ("quality", 13.12, 0.045, 97.2, True),
    ("balanced", 9.09, 0.049, 95.8, True),
    ("fast", 7.44, 0.062, 95.8, True),
    ("fast-max", 6.42, 0.066, 91.7, True),
]
L4 = [
    ("diffusers stock", 2.90, 0.0, None, False),
    ("vLLM-Omni", 2.27, 0.031, 100.0, False),
    ("torchao FP8", 1.87, 0.060, 98.6, False),
    ("turbo", 1.47, 0.037, 98.6, True),
    ("turbo-max", 1.26, 0.045, 100.0, True),
]


def panel(ax, rows, title, offsets):
    for (lab, s, lp, pose, ours) in rows:
        ax.scatter([s], [lp], s=64, color=OURS if ours else COMP, edgecolor="white", linewidth=2, zorder=3)
        txt = f"{lab}" + (f"  ({pose:.0f}% pose)" if pose is not None else "")
        dx, dy, ha = offsets.get(lab, (6, 4, "left"))
        far = abs(dx) > 20 or abs(dy) > 20                       # leader line for labels placed away from the dot
        ax.annotate(txt, (s, lp), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=8.5,
                    color=INK if ours else INK2, fontweight="bold" if ours else "normal",
                    arrowprops=dict(arrowstyle="-", color="#9e9e9e", lw=0.8, shrinkA=2, shrinkB=4) if far else None)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("seconds per image (median, 1x RTX PRO 6000)", fontsize=9, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.set_ylim(bottom=-0.006)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    panel(axes[0], FAL, "fal preset: 28 steps, true CFG 4.5", {
        "diffusers stock": (-6, 6, "right"), "vLLM-Omni exact": (6, 4, "left"), "exact": (6, -12, "left"),
        "SGLang + cache-dit": (6, -2, "left"), "vLLM-Omni + cache-dit": (6, 6, "left"), "fast-max": (-4, 24, "center"),
        "fast": (-24, -46, "center"), "balanced": (-10, -50, "left"), "cache-dit": (20, -66, "left"),
        "quality": (22, 22, "left")})
    axes[0].set_xlim(0, 42)
    panel(axes[1], L4, "lightning4 preset: 4 steps, CFG off", {
        "diffusers stock": (-6, 6, "right"), "turbo-max": (6, -12, "left"), "turbo": (6, -10, "left"),
        "turbo-3 (exp.)": (6, 4, "left")})
    axes[1].set_xlim(1.1, 3.05)
    axes[0].set_ylabel("LPIPS vs stock BF16 output (lower = closer)", fontsize=9, color=INK2)
    h = [plt.Line2D([], [], marker="o", ls="", color=OURS, markersize=8, label="this engine"),
         plt.Line2D([], [], marker="o", ls="", color=COMP, markersize=8, label="other systems (measured)")]
    fig.legend(handles=h, loc="upper right", frameon=False, fontsize=9, ncol=2)
    fig.text(0.01, 0.005, "72-image set (6 subjects x 12 poses). Pose agreement: VLM judge vs the stock output; "
             "+-3 points is noise at n = 72 (two exact-math systems score 97.2 % and 94.4 %).",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    out = Path(__file__).resolve().parent.parent / "docs" / "frontier.png"
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
