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
        accepted = explain(scene, products, proposals, [thresholds[p.name] for p in products], cfg)
        lap("match")
        if first:
            products = [
                relearn(p, k, accepted, scene, cells, thresholds[p.name]) for k, p in enumerate(products)
            ]
    found = outline(scene, small, products, accepted, 1 / ratio, image.shape[:2])
    lap("outline")
    found.sort(key=lambda f: (f.name, f.box[0]))
    return Result(found, thresholds, funnel, timings, scene.maps, ratio)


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


def explain(scene, products, proposals, thresholds, cfg: Config) -> list[Accepted]:
    """Choose the set of objects that best explains the image, strongest first (matching pursuit).

    Plain non-maximum suppression compares boxes, so it deletes a real fruit that overlaps a better one. Here each
    accepted object claims its pixels, and the remaining windows are scored again on what is still unclaimed: a
    duplicate has nothing left to stand on, while a half-hidden neighbour still does.
    """
    h, w = scene.maps.shape[1:]
    free = np.ones((h, w), np.float32)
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
        cv2.fillPoly(free, [polygon(products[k], window, scene.side)], 0.0)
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


def outline(scene, small, products, accepted, up: float, full_size) -> list[Found]:
    """Turn matched windows into true outlines with a watershed seeded by one marker per object."""
    if not accepted:
        return []
    h, w = small.shape[:2]
    markers = np.zeros((h, w), np.int32)
    reach = np.zeros((h, w), np.uint8)
    for item in accepted:
        cv2.fillPoly(reach, [polygon(products[item.k], item.window, scene.side, 1.08)], 1)
    product_like = scene.maps.max(axis=0) > 0.35
    markers[(reach == 0) | ~product_like] = 1  # background
    for i, item in reversed(list(enumerate(accepted))):  # strongest last, so that it wins where seeds overlap
        cv2.fillPoly(markers, [polygon(products[item.k], item.window, scene.side, 0.86)], i + 2)
    cv2.watershed(small, markers)
    found = []
    for i, item in enumerate(accepted):
        allowed = np.zeros((h, w), np.uint8)
        cv2.fillPoly(allowed, [polygon(products[item.k], item.window, scene.side, 1.08)], 255)
        region = cv2.bitwise_and(np.where(markers == i + 2, 255, 0).astype(np.uint8), allowed)
        region = cv2.morphologyEx(
            region, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = (
            max(contours, key=cv2.contourArea)[:, 0]
            if contours
            else polygon(products[item.k], item.window, scene.side)
        )
        contour = smooth((contour + 0.5) * up)
        contour = np.clip(contour, 0, (full_size[1] - 1, full_size[0] - 1)).astype(np.int32)
        found.append(Found(products[item.k].name, min(1.0, item.score), cv2.boundingRect(contour), contour))
    return found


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
