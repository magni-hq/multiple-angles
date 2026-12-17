"""Camera-pose prompt grammar of fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA.

Format (order matters): ``<sks> [azimuth] [elevation] [distance]``; 8 x 4 x 3 = 96 poses.
"""

from __future__ import annotations

AZIMUTHS = {  # degrees
    0: "front view",
    45: "front-right quarter view",
    90: "right side view",
    135: "back-right quarter view",
    180: "back view",
    225: "back-left quarter view",
    270: "left side view",
    315: "front-left quarter view",
}
ELEVATIONS = {-30: "low-angle shot", 0: "eye-level shot", 30: "elevated shot", 60: "high-angle shot"}
DISTANCES = {0.6: "close-up", 1.0: "medium shot", 1.8: "wide shot"}

TRIGGER = "<sks>"


def pose_prompt(azimuth: int, elevation: int = 0, distance: float = 1.0) -> str:
    return f"{TRIGGER} {AZIMUTHS[azimuth]} {ELEVATIONS[elevation]} {DISTANCES[distance]}"


def all_poses() -> list[tuple[int, int, float]]:
    return [(a, e, d) for a in AZIMUTHS for e in ELEVATIONS for d in DISTANCES]


# Fixed benchmark subset: spans every azimuth, elevation and distance at least once (12 poses).
BENCH_POSES: list[tuple[int, int, float]] = [
    (0, 0, 1.0), (45, 0, 1.0), (90, 0, 1.0), (135, 30, 1.0),
    (180, 0, 1.8), (225, -30, 1.0), (270, 0, 0.6), (315, 60, 1.0),
    (90, 60, 1.8), (0, -30, 0.6), (180, 30, 0.6), (45, 60, 1.8),
]
