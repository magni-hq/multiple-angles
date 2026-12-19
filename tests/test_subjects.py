"""The evaluation subject lists share no object with the training list or with each other (no GPU, no torch)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distill.subjects import CONFIRM, FRESH, OBJECTS, fresh_subjects  # noqa: E402


def test_fresh_set_is_new():
    assert len(FRESH) == len(set(FRESH)) == len(dict(fresh_subjects())) == 40
    for d in FRESH:
        assert not [o for o in OBJECTS if d.split(",")[0].endswith(" " + o)], d
    assert not set(FRESH) & set(CONFIRM)
