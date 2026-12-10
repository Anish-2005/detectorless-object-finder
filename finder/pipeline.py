"""The whole method, end to end: enrolled products + one image -> every instance."""

import time
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from . import colour, search
from .config import DEFAULT, Config
from .product import Product


@dataclass
class Found:
    """One object, in full-resolution pixels."""

    name: str
    score: float
    box: tuple[int, int, int, int]  # x, y, width, height
    contour: np.ndarray = field(repr=False)  # (n, 2) outline

    def as_dict(self) -> dict:
        x, y, w, h = self.box
        return {"label": self.name, "score": round(self.score, 3), "box": {"x": x, "y": y, "w": w, "h": h},
                "centre": [x + w // 2, y + h // 2], "outline": self.contour.tolist()}  # fmt: skip


@dataclass
class Result:
    found: list[Found]
    thresholds: dict[str, float]
    funnel: dict[str, dict]  # per product: windows alive after each cascade stage
    timings: dict[str, float]  # milliseconds
    maps: np.ndarray = field(repr=False)  # colour likelihood per product, working resolution
    edges: np.ndarray = field(repr=False)  # edge strength, working resolution
    tried: list[tuple[str, np.ndarray]] = field(
        repr=False
    )  # outlines that reached the last stage, full resolution
    scale: float = 1.0  # working resolution / full resolution


def find(image: np.ndarray, products: list[Product], cfg: Config = DEFAULT) -> Result:
    """Find every instance of every product in a BGR image."""
    if not products:
        raise ValueError("enrol at least one product first")
    started = time.perf_counter()
    timings: dict[str, float] = {}

    def lap(stage: str) -> None:
        nonlocal started
        now = time.perf_counter()
        timings[stage] = timings.get(stage, 0.0) + (now - started) * 1e3
        started = now

    ratio = min(1.0, cfg.work_size / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA) if ratio < 1 else image
    lab = cv2.cvtColor(cv2.medianBlur(small, 3), cv2.COLOR_BGR2LAB)
    cells = colour.quantise(lab)
    scene = search.measure(lab, np.empty((0, *cells.shape), np.float32))
    lap("edges + texture")
    # With relearning on, a rough first pass only has to find a few sure examples to widen the colour model from.
    rough = replace(cfg, stride=1.6 * cfg.stride, scales=cfg.scales[1::2], stage3_keep=40, refine_rounds=1)
    for attempt in range(2 if cfg.relearn else 1):
        first = cfg.relearn and attempt == 0
        tables = colour.likelihood_tables([p.colour for p in products], cells)
        scene.maps = colour.likelihood_maps(tables, cells)
        lap("colour")
        thresholds = {p.name: calibrate(scene, k, p, cfg) for k, p in enumerate(products)}
        lap("calibrate")
        proposals, funnel = [], {}
        for k, product in enumerate(products):
            windows, funnel[product.name] = search.candidates(scene, k, product, rough if first else cfg)
            proposals.append(windows)
        lap("search")
        limits = [thresholds[p.name] for p in products]
        free = np.ones(cells.shape, np.float32)
        accepted = explain(scene, products, proposals, limits, cfg, free)
        if not first and accepted:  # look again, behind what was just found
            behind = replace(cfg, min_visible=cfg.min_visible_behind)
            hidden = [search.candidates(scene, k, p, behind, free)[0] for k, p in enumerate(products)]
            accepted += explain(scene, products, hidden, limits, behind, free)
        lap("match")
        if first:
            products = [
                relearn(p, k, accepted, scene, cells, thresholds[p.name]) for k, p in enumerate(products)
            ]
    found = outline(scene, products, accepted, 1 / ratio, image.shape[:2])
    lap("outline")
    found.sort(key=lambda f: (f.name, f.box[0]))
    tried = [
        (p.name, polygon(p, window, scene.side) / ratio)
        for p, windows in zip(products, proposals, strict=True)
        for window in windows
    ]
    return Result(
        found, thresholds, funnel, timings, scene.maps, cv2.magnitude(scene.gx, scene.gy), tried, ratio
    )


def calibrate(scene: search.Scene, k: int, product: Product, cfg: Config) -> float:
    """Pick the match threshold from the product itself, so that nobody has to tune one per product.

    The example supplies its own positives (itself: nudged, resized) and its own near misses (half-off, too small, too
    big). The threshold goes between the two. Only products present in this scene can be calibrated this way; the
    best-scoring window stands in for the example, which lets a saved product be used on a new photo.
    """
    low, high = cfg.threshold_bounds
    quick = replace(cfg, stride=0.16, stage3_keep=1, refine_rounds=1, scales=cfg.scales[1::2])
    best, _ = search.candidates(scene, k, product, quick)
    if not len(best):
        return (low + high) / 2
    rng = np.random.default_rng(0)
    base = min(product.size) * scene.side * best[0, 2]
    good = np.repeat(best[:1], 60, axis=0)
    good[:, :2] += rng.uniform(-0.07, 0.07, (60, 2)) * base
    good[:, 2] *= rng.uniform(0.92, 1.09, 60)
    bad = np.repeat(best[:1], 120, axis=0)
    way = rng.uniform(0, 2 * np.pi, 120)
    far = np.where(np.arange(120) < 80, rng.uniform(0.38, 0.55, 120), 0.0) * base
    bad[:, 0] += far * np.cos(way)
    bad[:, 1] += far * np.sin(way)
    bad[80:, 2] *= np.where(np.arange(40) < 20, rng.uniform(0.45, 0.6, 40), rng.uniform(1.6, 1.9, 40))
    worst_good = np.percentile(search.score(scene, k, product, good, cfg), 10)
    best_bad = np.percentile(search.score(scene, k, product, bad, cfg), 90)
    return float(np.clip((worst_good + best_bad) / 2, low, high))


@dataclass
class Accepted:
    k: int  # product index
    window: np.ndarray
    score: float


def explain(scene, products, proposals, thresholds, cfg: Config, free: np.ndarray) -> list[Accepted]:
    """Choose the set of objects that best explains the image, strongest first (matching pursuit).

    Plain non-maximum suppression compares boxes, so it deletes a real fruit that overlaps a better one. Here each
    accepted object claims its pixels, and the remaining windows are scored again on what is still unclaimed: a
    duplicate has nothing left to stand on, while a half-hidden neighbour still does. ``free`` is updated in place.
    """
    accepted: list[Accepted] = []
    alive = [windows.copy() for windows in proposals]
    scores = [search.score(scene, k, p, alive[k], cfg, free) for k, p in enumerate(products)]
    while True:
        tops = [(s.max() - thresholds[k], k) for k, s in enumerate(scores) if len(s)]
        if not tops:
            break
        margin, k = max(tops)
        if margin < 0:
            break
        i = int(scores[k].argmax())
        window = alive[k][i]
        accepted.append(Accepted(k, window, float(scores[k][i])))
        cv2.fillPoly(free, [polygon(products[k], window, scene.side, 1.04)], 0.0)
        alive[k], scores[k] = np.delete(alive[k], i, axis=0), np.delete(scores[k], i)
        for j, p in enumerate(products):  # only windows near the new object can have changed
            if len(alive[j]):
                reach = (
                    1.5 * max(*p.size, *products[k].size) * scene.side * np.maximum(alive[j][:, 2], window[2])
                )
                near = np.hypot(alive[j][:, 0] - window[0], alive[j][:, 1] - window[1]) < reach
                if near.any():
                    scores[j][near] = search.score(scene, j, p, alive[j][near], cfg, free)
    return accepted


def polygon(product: Product, window: np.ndarray, side: int, shrink: float = 1.0) -> np.ndarray:
    size = (product.size[0] * side, product.size[1] * side)
    px, py = search.place(product.outline[:, :2] * shrink, window[None], size)
    return np.rint(np.stack([px[0], py[0]], axis=1)).astype(np.int32)


def relearn(product: Product, k: int, accepted, scene, cells, threshold: float) -> Product:
    """Widen the colour model using the first pass's confident finds (one round of self-training)."""
    mask = np.zeros(cells.shape, np.uint8)
    for item in accepted:
        if item.k == k and item.score >= threshold + 0.05:
            cv2.fillPoly(mask, [polygon(product, item.window, scene.side, 0.85)], 1)
    if mask.sum() < 50:
        return product
    return replace(product, colour=0.5 * product.colour + 0.5 * colour.histogram(cells[mask > 0]))


def outline(scene, products, accepted, up: float, full_size) -> list[Found]:
    """Turn matched windows into true outlines. Objects found earlier are nearer, so later ones lose the overlap."""
    h, w = scene.codes.shape
    free = np.ones((h, w), np.float32)
    found = []
    for item in accepted:
        traced = trace(scene, products[item.k], item.window, free)
        region = np.zeros((h, w), np.uint8)
        cv2.fillPoly(region, [np.rint(smooth(traced)).astype(np.int32)], 255)
        region[free == 0] = 0
        free[region > 0] = 0
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour = smooth((max(contours, key=cv2.contourArea)[:, 0] + 0.5) * up)
        contour = np.clip(contour, 0, (full_size[1] - 1, full_size[0] - 1)).astype(np.int32)
        found.append(Found(products[item.k].name, min(1.0, item.score), cv2.boundingRect(contour), contour))
    return found


def trace(scene, product: Product, window: np.ndarray, free: np.ndarray, reach: float = 0.13) -> np.ndarray:
    """Bend the template outline onto the object's real edge: the best closed path through the edge map, by dynamic
    programming. Each outline point may slide along its normal, by at most one step more or less than its neighbour.
    """
    size = (product.size[0] * scene.side, product.size[1] * scene.side)
    px, py = search.place(product.outline[:, :2], window[None], size)
    turn = np.deg2rad(window[3])
    nx = product.outline[:, 2] * np.cos(turn) - product.outline[:, 3] * np.sin(turn)
    ny = product.outline[:, 2] * np.sin(turn) + product.outline[:, 3] * np.cos(turn)
    slide = np.linspace(-reach, reach, 21) * min(size) * window[2]
    x, y = px.T + nx[:, None] * slide, py.T + ny[:, None] * slide
    edge = np.abs(search.read(scene.gx, x, y) * nx[:, None] + search.read(scene.gy, x, y) * ny[:, None])
    # Behind a nearer object there is no edge to follow, so stay on the template there.
    gain = edge * search.read(free, x, y) - 0.15 * (slide / slide[-1]) ** 2

    count = len(gain)
    best, came = gain[0], []
    for i in range(1, 3 * count):  # three laps; the middle one has forgotten where the path began
        padded = np.pad(best, 1, constant_values=-np.inf)
        steps = np.stack([padded[:-2] - 0.04, padded[1:-1], padded[2:] - 0.04])
        move = steps.argmax(axis=0)
        came.append(move - 1)
        best = steps[move, np.arange(len(slide))] + gain[i % count]
    at = int(best.argmax())
    path = np.zeros(3 * count, int)
    for i in range(3 * count - 1, 0, -1):
        path[i] = at
        at += came[i - 1][at]
    chosen = path[count : 2 * count]
    rows = np.arange(count)
    return np.stack([x[rows, chosen], y[rows, chosen]], axis=1)


def smooth(contour: np.ndarray, points: int = 120, sigma: float = 1.6) -> np.ndarray:
    """Evenly spaced, lightly smoothed version of a closed contour."""
    closed = np.vstack([contour, contour[:1]]).astype(np.float64)
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    wanted = np.linspace(0, along[-1], points, endpoint=False)
    even = np.stack([np.interp(wanted, along, closed[:, i]) for i in (0, 1)], axis=1)
    reach = np.arange(-4, 5)
    kernel = np.exp(-0.5 * (reach / sigma) ** 2)
    kernel /= kernel.sum()
    return sum(
        weight * np.roll(even, int(shift), axis=0) for weight, shift in zip(kernel, reach, strict=True)
    )
