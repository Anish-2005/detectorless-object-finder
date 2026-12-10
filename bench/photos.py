"""Does the answer depend on which fruit you point at? Try many examples, on their own photo and on the other one.

python bench/photos.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from finder import enrol, find
from finder.__main__ import read_image

# Counted by eye: every fruit of which more than a sliver shows.
TRUTH = {"fruit.jpg": {"apple": 5, "orange": 4}, "fruit_pile.jpg": {"apple": 4, "orange": 4}}
EXAMPLES = {
    "fruit.jpg": {
        "apple": [(201, 474, 164, 153), (47, 451, 154, 159), (158, 339, 153, 157)],
        "orange": [(634, 418, 199, 198), (683, 270, 189, 175), (815, 410, 175, 190)],
    },
    "fruit_pile.jpg": {
        "apple": [(124, 386, 188, 190), (311, 390, 183, 176)],
        "orange": [(480, 313, 236, 229), (528, 150, 217, 190), (693, 297, 206, 220)],
    },
}


def main() -> None:
    images = {name: read_image(ROOT / "images" / name) for name in TRUTH}
    runs = expected = missed = extra = 0
    for source, examples in EXAMPLES.items():
        for apple in examples["apple"]:
            for orange in examples["orange"]:
                products = [enrol("apple", images[source], apple), enrol("orange", images[source], orange)]
                for target, truth in TRUTH.items():
                    names = [f.name for f in find(images[target], products).found]
                    counts = {name: names.count(name) for name in truth}
                    runs += 1
                    expected += sum(truth.values())
                    missed += sum(max(0, truth[n] - counts[n]) for n in truth)
                    extra += sum(max(0, counts[n] - truth[n]) for n in truth)
                    note = "" if counts == truth else f"   expected {truth}"
                    print(f"learned from {source:<15} searched {target:<15} {counts}{note}")
    print(f"{runs} runs: {expected - missed} of {expected} fruits found, {extra} extra")


if __name__ == "__main__":
    main()
