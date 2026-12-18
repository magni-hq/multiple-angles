"""Training subjects for the few-step student (disjoint from the benchmark subjects in bench/inputs.py).

Deterministic: a fixed product of object categories and attribute phrasings, minus anything that names a benchmark
subject. Images are generated like the benchmark inputs (blank canvas -> base model), see modal_apps/distill_data.py.
"""

from __future__ import annotations

import random

OBJECTS = [
    "backpack", "desk lamp", "coffee mug", "wristwatch", "bicycle helmet", "electric guitar", "teddy bear",
    "potted cactus", "vintage camera", "headphones", "skateboard", "rubber duck", "table fan", "wooden stool",
    "hiking boot", "fire hydrant", "mailbox", "hourglass", "globe", "toaster", "kettle", "violin", "trumpet",
    "lantern", "birdhouse", "sofa", "office chair", "bar stool", "floor lamp", "bookshelf", "suitcase",
    "handbag", "baseball cap", "cowboy hat", "high-heeled shoe", "rain boot", "motorcycle", "scooter",
    "pickup truck", "school bus", "sailboat", "airplane model", "drone", "robot vacuum", "game controller",
    "typewriter", "sewing machine", "telephone", "radio", "microphone", "loudspeaker", "flower vase",
    "fruit bowl", "cake", "burger", "pineapple", "watermelon", "pumpkin", "sneaker", "teapot", "robot",
    "armchair", "car", "dog", "cat", "rabbit", "horse figurine", "dinosaur toy", "knight figurine",
    "astronaut figurine", "man in a suit, full body, standing", "child in a red hoodie, full body, standing",
    "elderly man with a cane, full body, standing", "woman in a green dress, full body, standing",
]
MATERIALS = ["red", "matte black", "bright yellow", "pastel pink", "navy blue", "olive green", "white", "orange",
             "brushed aluminium", "polished wood", "transparent glass", "chrome", "knitted wool", "leather",
             "ceramic", "plastic", "bronze", "denim", "rattan", "marble"]

# phrasings of the benchmark subjects (bench/inputs.py) must not appear
EXCLUDE = ("red laces", "blue ceramic teapot", "tin toy robot", "green upholstery", "yellow raincoat",
           "red vintage convertible", "red convertible")


def subjects(n: int = 300, seed: int = 7) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        obj = rng.choice(OBJECTS)
        mat = rng.choice(MATERIALS)
        people = "full body" in obj
        desc = obj if people else f"a {mat} {obj}"
        if people:
            desc = f"a {obj}"
        if desc in seen or any(e in desc for e in EXCLUDE):
            continue
        seen.add(desc)
        out.append((f"s{len(out):03d}", desc))
    return out
