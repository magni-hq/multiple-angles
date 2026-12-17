"""Pure-Python checks of the pose prompt grammar (no GPU, no torch)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.prompts import AZIMUTHS, BENCH_POSES, DISTANCES, ELEVATIONS, all_poses, pose_prompt  # noqa: E402


def test_grammar_size():
    assert len(all_poses()) == 8 * 4 * 3 == 96
    assert len(set(pose_prompt(*p) for p in all_poses())) == 96


def test_prompt_format_and_order():
    assert pose_prompt(90, 30, 1.0) == "<sks> right side view elevated shot medium shot"
    assert pose_prompt(315, -30, 0.6) == "<sks> front-left quarter view low-angle shot close-up"


def test_bench_poses_cover_every_value():
    assert {a for a, _, _ in BENCH_POSES} == set(AZIMUTHS)
    assert {e for _, e, _ in BENCH_POSES} == set(ELEVATIONS)
    assert {d for _, _, d in BENCH_POSES} == set(DISTANCES)
    assert len(BENCH_POSES) == 12 and len(set(BENCH_POSES)) == 12
