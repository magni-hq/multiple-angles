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


# Confirmation set (modal_apps/heldout.py, --split confirm): categories in neither OBJECTS nor bench/inputs.py. Used only to
# confirm a configuration that was already chosen on the benchmark and held-out sets.
CONFIRM = [
    "a red wheelbarrow", "a yellow excavator", "a wooden rocking horse", "a brass telescope on a tripod",
    "a green garden watering can", "a silver espresso machine", "a blue stroller", "a black grand piano",
    "a white drum kit", "a copper cooking pot with a lid", "a striped beach umbrella", "a wicker picnic basket",
    "an orange camping tent", "a red tractor", "a yellow taxi", "a steam locomotive", "a hot air balloon",
    "a red double-decker bus", "a blue canoe", "a black wheelchair", "a wooden chess knight piece",
    "a pair of ice skates", "a boxing glove", "a tennis racket", "a golf bag with clubs", "a red fire extinguisher",
    "a green parrot", "an elephant", "a penguin", "a turtle", "a fox", "an owl", "a goldfish",
    "a stack of pancakes", "an ice cream cone", "a croissant", "a wedding dress on a mannequin", "a samurai armor",
    "a treasure chest", "a cuckoo clock", "a grandfather clock", "a vending machine", "a barber chair",
    "a wooden barrel", "a stone gargoyle statue", "a desktop computer monitor with a keyboard",
    "a chef in a white uniform, full body, standing", "a firefighter in full gear, full body, standing",
]


# Second unseen set (--split fresh): categories in none of the lists above nor in bench/inputs.py. Used once, for D-038.
FRESH = [
    "a red accordion", "a brass saxophone", "a wooden sled", "a red popcorn machine", "a red gumball machine",
    "a yellow forklift", "a blue tow truck", "a white ambulance", "a green helicopter", "a wooden hay wagon",
    "a white golf cart", "a red lawn mower", "a white baby crib", "a wooden rocking chair", "a blue dentist chair",
    "a black treadmill", "a gray exercise bike", "a red mountain bike", "a colorful jukebox", "a pinball machine",
    "a slot machine", "an antique brass cash register", "a white gas stove", "a black microwave oven",
    "a white washing machine", "an old wooden television set", "a black barbecue grill", "a pink dollhouse",
    "a golden birdcage", "a stone wishing well", "a wooden windmill", "a red and white lighthouse model", "a lion",
    "a black and white cow", "a giraffe", "a pink pig", "a green frog", "a red crab",
    "a construction worker in an orange vest, full body, standing", "a ballerina in a white tutu, full body, standing",
]


def confirm_subjects() -> list[tuple[str, str]]:
    return [(f"c{i:03d}", d) for i, d in enumerate(CONFIRM)]


def fresh_subjects() -> list[tuple[str, str]]:
    return [(f"f{i:03d}", d) for i, d in enumerate(FRESH)]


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
