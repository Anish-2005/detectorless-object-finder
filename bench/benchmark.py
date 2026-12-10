"""How accurate and how light is it? Enrol once, then run on many random scenes it has never seen.

    python bench/benchmark.py [scenes]

Timings use one CPU thread, as a stand-in for a small edge board.
"""

import sys
import tracemalloc
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from finder import enrol, find
from tests.scenes import box_of, draw

SIZE = (600, 800)


def random_scene(rng: np.random.Generator):
    """4-5 of each fruit in random places and sizes, some touching or overlapping, on a random background."""
    objects: list[tuple] = []
    wanted = ["apple"] * rng.integers(4, 6) + ["orange"] * rng.integers(4, 6)
    for name in wanted:
        for _ in range(400):
            width = rng.uniform(85, 140)
            x, y = (
                rng.uniform(width / 2 + 4, SIZE[1] - width / 2 - 4),
                rng.uniform(width / 2 + 4, SIZE[0] - width / 2 - 4),
            )
            # Centres no closer than 85% of touching distance: overlaps hide up to about a tenth of a fruit.
            if all(np.hypot(x - o[1], y - o[2]) > 0.85 * (width + o[3]) / 2 for o in objects):
                objects.append((name, x, y, width))
                break
    tone = (
        rng.uniform((110, 110, 110), (225, 225, 225))
        if rng.random() < 0.6
        else rng.uniform((30, 60, 90), (90, 110, 140))
    )
    image = draw(
        objects,
        SIZE,
        background=tuple(tone),
        seed=int(rng.integers(1e9)),
        noise=rng.uniform(2, 9),
        light=rng.uniform(-0.3, 0.3),
    )
    return image, objects


def main(scenes: int) -> None:
    cv2.setNumThreads(1)
    rng = np.random.default_rng(7)
    examples = [("apple", 200, 300, 115), ("orange", 560, 300, 112)]
    photo = draw(examples, SIZE)
    products = [enrol(o[0], photo, box_of(o)) for o in examples]
    find(photo, products)  # warm up

    hit = missed = false = perfect = 0
    total, stages = [], {}
    for _ in range(scenes):
        image, truth = random_scene(rng)
        result = find(image, products)
        left = list(truth)
        for f in result.found:
            x, y, w, h = f.box
            match = [
                o
                for o in left
                if o[0] == f.name and np.hypot(x + w / 2 - o[1], y + h / 2 - o[2]) < 0.25 * o[3]
            ]
            if match:
                left.remove(match[0])
                hit += 1
            else:
                false += 1
        missed += len(left)
        perfect += not left and len(result.found) == len(truth)
        total.append(sum(result.timings.values()))
        for stage, ms in result.timings.items():
            stages.setdefault(stage, []).append(ms)

    tracemalloc.start()
    find(image, products)
    peak = tracemalloc.get_traced_memory()[1]
    funnel = result.funnel["apple"]
    print(f"scenes            {scenes}, {hit + missed} objects")
    print(f"recall            {hit / (hit + missed):.1%}  ({missed} missed)")
    print(f"precision         {hit / max(hit + false, 1):.1%}  ({false} false)")
    print(f"perfect scenes    {perfect}/{scenes}")
    print(f"time per photo    median {np.median(total):.0f} ms, one CPU thread")
    for stage, ms in stages.items():
        print(f"  {stage:<16}{np.median(ms):6.0f} ms")
    print(f"working memory    {peak / 1e6:.0f} MB")
    print(f"cascade (apple)   {' -> '.join(f'{v:,}' for v in funnel.values())} windows")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
